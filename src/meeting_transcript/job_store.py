import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .audio import CORE_SECONDS, RATE


TERMINAL = {"completed", "cancelled", "failed"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS job (
    id TEXT PRIMARY KEY, audio_sha TEXT NOT NULL, language TEXT NOT NULL, speakers INTEGER NOT NULL,
    frames INTEGER NOT NULL, pipeline TEXT NOT NULL, state TEXT NOT NULL, next_window INTEGER DEFAULT 0,
    generation INTEGER DEFAULT 0, error TEXT
);
CREATE TABLE IF NOT EXISTS segment (
    id INTEGER PRIMARY KEY, job TEXT NOT NULL REFERENCES job(id), window INTEGER NOT NULL,
    ordinal INTEGER NOT NULL, start REAL NOT NULL, end REAL NOT NULL, text TEXT NOT NULL,
    words TEXT NOT NULL, embedding BLOB NOT NULL, UNIQUE(job,window,ordinal)
);
CREATE INDEX IF NOT EXISTS segment_job ON segment(job,id);
CREATE VIRTUAL TABLE IF NOT EXISTS segment_fts USING fts5(text, content='segment', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS segment_insert AFTER INSERT ON segment BEGIN
    INSERT INTO segment_fts(rowid,text) VALUES(new.id,new.text);
END;
CREATE TABLE IF NOT EXISTS event (
    seq INTEGER PRIMARY KEY, job TEXT NOT NULL REFERENCES job(id), kind TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS event_job ON event(job,seq);
"""


class Interrupted(Exception):
    """The processing attempt was cancelled, superseded or stopped."""


def append_event(db, job, kind, payload):
    db.execute("INSERT INTO event(job,kind,payload) VALUES(?,?,?)", (job, kind, json.dumps(payload)))


def require_job(db, job):
    row = db.execute("SELECT * FROM job WHERE id=?", (job,)).fetchone()
    if row is None:
        raise KeyError(job)
    return dict(row)


def unpack(row):
    return {**{k: row[k] for k in ("id", "window", "start", "end", "text")},
            "words": json.loads(row["words"])}


def require_attempt(row, generation):
    if row["state"] != "running" or row["generation"] != generation:
        raise Interrupted()


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.audio = self.root / "audio"
        self.audio.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def connection(self, *, write=False):
        db = sqlite3.connect(self.root / "jobs.sqlite3", timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        finally:
            db.close()

    def submit(self, digest, language, speakers, frames, pipeline):
        identity = json.dumps([digest, language, speakers, pipeline]).encode()
        job = hashlib.sha256(identity).hexdigest()
        with self.connection(write=True) as db:
            inserted = db.execute(
                "INSERT OR IGNORE INTO job(id,audio_sha,language,speakers,frames,pipeline,state) "
                "VALUES(?,?,?,?,?,?,'queued')", (job, digest, language, speakers, frames, pipeline))
            if inserted.rowcount:
                append_event(db, job, "queued", {})
            return require_job(db, job)

    def get(self, job):
        with self.connection() as db:
            return require_job(db, job)

    def claim(self):
        with self.connection(write=True) as db:
            row = db.execute("SELECT id,state,next_window FROM job WHERE state IN ('running','queued') "
                             "ORDER BY (state='running') DESC,rowid LIMIT 1").fetchone()
            if row is None:
                return None
            job = row["id"]
            db.execute("UPDATE job SET state='running',generation=generation+1 WHERE id=?", (job,))
            append_event(db, job, "started", {"next_window": row["next_window"]})
            return require_job(db, job)

    def change(self, job, action):
        with self.connection(write=True) as db:
            state = require_job(db, job)["state"]
            if action == "cancel" and state in {"queued", "running"}:
                new = "cancelled"
            elif action == "resume" and state in {"cancelled", "failed"}:
                new = "queued"
            else:
                return require_job(db, job)
            db.execute("UPDATE job SET state=?,generation=generation+1,error=NULL WHERE id=?", (new, job))
            append_event(db, job, new, {})
            return require_job(db, job)

    def checkpoint(self, job, generation, window, segments, vectors):
        with self.connection(write=True) as db:
            row = require_job(db, job)
            require_attempt(row, generation)
            if row["next_window"] != window:
                raise Interrupted()
            updates = []
            for ordinal, (seg, vec) in enumerate(zip(segments, vectors, strict=True)):
                cursor = db.execute("INSERT INTO segment(job,window,ordinal,start,end,text,words,embedding) "
                                    "VALUES(?,?,?,?,?,?,?,?)", (job, window, ordinal, seg["start"], seg["end"],
                                    seg["text"], json.dumps(seg["words"]), np.asarray(vec, dtype="<f4").tobytes()))
                updates.append({"id": cursor.lastrowid, "text": seg["text"], "start": seg["start"], "end": seg["end"]})
            db.execute("UPDATE job SET next_window=next_window+1 WHERE id=?", (job,))
            append_event(db, job, "window", {"window": window, "segments": updates})

    def segments(self, job, after=0, limit=100):
        with self.connection() as db:
            require_job(db, job)
            return [unpack(r) for r in db.execute(
                "SELECT * FROM segment WHERE job=? AND id>? ORDER BY id LIMIT ?", (job, after, limit))]

    def finish(self, job, generation, attributed):
        with self.connection(write=True) as db:
            row = require_job(db, job)
            require_attempt(row, generation)
            core_frames = RATE * CORE_SECONDS
            if row["next_window"] != (row["frames"] + core_frames - 1) // core_frames:
                raise ValueError("Incomplete audio checkpoint")
            expected = {r[0] for r in db.execute("SELECT id FROM segment WHERE job=?", (job,))}
            if len(attributed) != len(expected) or {sid for sid, _ in attributed} != expected:
                raise ValueError("Incomplete segment attribution")
            for sid, words in attributed:
                if db.execute("UPDATE segment SET words=? WHERE id=? AND job=?",
                              (json.dumps(words), sid, job)).rowcount != 1:
                    raise ValueError("Missing segment during attribution")
            db.execute("UPDATE job SET state='completed' WHERE id=?", (job,))
            append_event(db, job, "completed", {"speakers_final": True})

    def fail(self, job, generation, reason):
        with self.connection(write=True) as db:
            changed = db.execute("UPDATE job SET state='failed',error=? WHERE id=? AND generation=? "
                                 "AND state='running'", (reason, job, generation))
            if changed.rowcount:
                append_event(db, job, "failed", {"error": reason})

    def events(self, job, after):
        with self.connection() as db:
            db.execute("BEGIN")
            state = require_job(db, job)["state"]
            rows = db.execute("SELECT seq,kind,payload FROM event WHERE job=? AND seq>? ORDER BY seq LIMIT 100",
                              (job, after)).fetchall()
            last = db.execute("SELECT max(seq) FROM event WHERE job=?", (job,)).fetchone()[0]
            events = [{"seq": r["seq"], "kind": r["kind"], **json.loads(r["payload"])} for r in rows]
            return events, last, state

    def search(self, job, query, limit, vector=None):
        with self.connection() as db:
            require_job(db, job)
            if vector is None:
                phrase = '"' + query.replace('"', '""') + '"'
                rows = db.execute("SELECT s.*,bm25(segment_fts) AS rank FROM segment_fts "
                                  "JOIN segment s ON s.id=segment_fts.rowid WHERE segment_fts MATCH ? "
                                  "AND s.job=? ORDER BY rank,s.id LIMIT ?", (phrase, job, limit))
                return [unpack(r) for r in rows]
            ranked = [(float(np.frombuffer(r["embedding"], dtype="<f4") @ vector), r["id"])
                      for r in db.execute("SELECT id,embedding FROM segment WHERE job=?", (job,))]
            best = sorted(ranked, key=lambda pair: (-pair[0], pair[1]))[:limit]
            return [{**unpack(db.execute("SELECT * FROM segment WHERE id=?", (sid,)).fetchone()),
                     "cosine": score} for score, sid in best]
