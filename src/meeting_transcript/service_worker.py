import hashlib
import logging
from threading import Event

from faster_whisper import WhisperModel

from .asr import decode_window
from .audio import windows
from .corpus import prepare
from .diarization import SpeakerEncoder, align, mono_turns
from .job_store import Interrupted, require_attempt
from .search_encoder import SearchEncoder, service_assets
from .speaker_data import MODEL_FILE


def split_segments(words):
    groups = []
    for word in words:
        if not groups or len(groups[-1]) == 32 or word["start"] - groups[-1][-1]["end"] > 1.0:
            groups.append([])
        groups[-1].append(word)
    return [{"start": min(w["start"] for w in group), "end": max(w["end"] for w in group),
             "text": " ".join(w["text"] for w in group), "words": group} for group in groups]


class Models:
    def __init__(self, data):
        prepare(data, download=False, artifacts=service_assets())
        manifest = "\n".join(name + ":" + digest for name, _, digest in service_assets())
        self.version = "service-v1-" + hashlib.sha256(manifest.encode()).hexdigest()
        self.asr = WhisperModel(str(data / "whisper-tiny"), device="cpu", compute_type="int8",
                                cpu_threads=4, local_files_only=True)
        self.search = SearchEncoder(data / "search")
        self.speaker = SpeakerEncoder(data / MODEL_FILE)

    def words(self, window, language):
        return list(decode_window(window, self.asr, language))

    def turns(self, path, speakers, check):
        def encode(samples):
            check()
            return self.speaker(samples)
        return mono_turns(path, encode, speakers, check=check)


class Worker:
    def __init__(self, store, models):
        self.store = store
        self.models = models
        self.stop = Event()
        self.wake = Event()

    def run(self):
        while not self.stop.is_set():
            self.wake.clear()
            job = self.store.claim()
            if job is None:
                self.wake.wait(0.25)
                continue
            try:
                self.process(job)
            except Interrupted:
                continue
            except Exception as exc:
                logging.getLogger(__name__).exception("Transcription failed for %s", job["id"])
                self.store.fail(job["id"], job["generation"], str(exc)[:240])

    def process(self, job):
        key, gen = job["id"], job["generation"]
        path = self.store.audio / (job["audio_sha"] + ".wav")

        def check():
            if self.stop.is_set():
                raise Interrupted()
            require_attempt(self.store.get(key), gen)

        check()
        if self.models.version != job["pipeline"]:
            raise ValueError("Job belongs to a different pipeline version")
        with path.open("rb") as audio:
            if hashlib.file_digest(audio, "sha256").hexdigest() != job["audio_sha"]:
                raise ValueError("Stored recording checksum mismatch")
        cursor = job["next_window"]
        for index, window in enumerate(windows(path, start_window=cursor), start=cursor):
            check()
            segments = split_segments(self.models.words(window, job["language"]))
            vectors = self.models.search([s["text"] for s in segments])
            check()
            self.store.checkpoint(key, gen, index, segments, vectors)
        check()
        turns = self.models.turns(path, job["speakers"], check)
        after = 0
        segments = []
        while page := self.store.segments(key, after, 100):
            check()
            segments.extend(page)
            after = page[-1]["id"]
        words = iter(align([w for seg in segments for w in seg["words"]], turns))
        attributed = [(seg["id"], [next(words) for _ in seg["words"]]) for seg in segments]
        check()
        self.store.finish(key, gen, attributed)
