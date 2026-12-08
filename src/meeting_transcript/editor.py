from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .job_store import require_job


class Correction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=0, strict=True)
    text: str | None = Field(default=None, max_length=4000)
    speaker: str | None = Field(default=None, max_length=80)

    @field_validator("text", "speaker")
    @classmethod
    def trim(cls, value):
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Use null to restore the original value")
        return value


def attach_editor(app, store):
    folder = Path(__file__).with_name("web")
    with store.connection(write=True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS correction (
            segment_id INTEGER PRIMARY KEY REFERENCES segment(id), revision INTEGER NOT NULL,
            text TEXT, speaker TEXT)""")
    routes = APIRouter()

    @routes.get("/")
    def editor():
        return FileResponse(folder / "index.html")

    @routes.get("/jobs/{job}/corrections")
    def list_corrections(job: str):
        with store.connection() as db:
            require_job(db, job)
            return [dict(row) for row in db.execute(
                "SELECT c.* FROM correction c JOIN segment s ON c.segment_id=s.id WHERE s.job=? ORDER BY s.id",
                (job,))]

    @routes.put("/jobs/{job}/segments/{sid}/correction")
    def save(job: str, sid: int, update: Correction):
        with store.connection(write=True) as db:
            if require_job(db, job)["state"] != "completed":
                raise HTTPException(409, "Wait for speaker attribution to finish before editing")
            if db.execute("SELECT 1 FROM segment WHERE id=? AND job=?", (sid, job)).fetchone() is None:
                raise HTTPException(404, "Unknown segment")
            row = db.execute("SELECT revision FROM correction WHERE segment_id=?", (sid,)).fetchone()
            current = row["revision"] if row else 0
            if update.revision != current:
                raise HTTPException(409, "Another edit was saved. Reload this segment before saving.")
            db.execute("""INSERT INTO correction(segment_id,revision,text,speaker) VALUES(?,?,?,?)
                          ON CONFLICT(segment_id) DO UPDATE SET revision=excluded.revision,
                          text=excluded.text,speaker=excluded.speaker""",
                       (sid, current + 1, update.text, update.speaker))
            return {"segment_id": sid, "revision": current + 1, "text": update.text, "speaker": update.speaker}

    app.include_router(routes)
    app.mount("/assets", StaticFiles(directory=folder / "assets"), name="assets")
