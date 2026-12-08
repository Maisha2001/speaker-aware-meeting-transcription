import argparse
import asyncio
import hashlib
import os
import tempfile
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from filelock import FileLock
from faster_whisper.tokenizer import _LANGUAGE_CODES
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.websockets import WebSocketDisconnect

from .audio import RATE
from .corpus import prepare
from .editor import attach_editor
from .job_store import Store, TERMINAL
from .search_encoder import service_assets
from .service_worker import Models, Worker

MAX_FRAMES = 3600 * RATE
MAX_BYTES = MAX_FRAMES * 2 + 65536


def same_origin(headers):
    origin = headers.get("origin")
    if origin is None:
        return True
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and parsed.netloc == headers.get("host")


def validate_wav(path):
    try:
        with wave.open(str(path), "rb") as stream:
            frames = stream.getnframes()
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, RATE):
                raise ValueError("Use mono 16 kHz, 16-bit PCM WAV")
            if not 0 < frames <= MAX_FRAMES:
                raise ValueError("Recording must contain up to one hour of audio")
            stream.setpos(frames - 1)
            if len(stream.readframes(1)) != 2:
                raise ValueError("Incomplete WAV data")
            return frames
    except (wave.Error, EOFError) as exc:
        raise ValueError("Invalid PCM WAV file") from exc


def create_app(root, models):
    store = Store(root)
    worker = Worker(store, models)

    @asynccontextmanager
    async def lifespan(app):
        with FileLock(str(store.root / "worker.lock"), timeout=0):
            worker.stop.clear()
            thread = Thread(target=worker.run, name="transcription-worker")
            thread.start()
            try:
                yield
            finally:
                worker.stop.set()
                worker.wake.set()
                await asyncio.to_thread(thread.join)

    app = FastAPI(title="Meeting Transcription", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def check_origin(request, call_next):
        if not same_origin(request.headers):
            return JSONResponse({"detail": "Cross-origin request"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"detail": "Unknown job"}, status_code=404)

    @app.post("/jobs", status_code=202)
    async def submit(request: Request, language: str = "en", speakers: int = Query(4, ge=1, le=16)):
        if language not in _LANGUAGE_CODES:
            raise HTTPException(422, "Unsupported Whisper language code")
        if request.headers.get("content-type", "").partition(";")[0].lower() != "audio/wav":
            raise HTTPException(415, "Send a WAV file with Content-Type: audio/wav")
        total = 0
        sha = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=store.audio, suffix=".partial", delete=False) as stream:
            temp = Path(stream.name)
        try:
            with temp.open("wb") as stream:
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise HTTPException(413, "WAV exceeds upload limit")
                    stream.write(chunk)
                    sha.update(chunk)
            try:
                frames = validate_wav(temp)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            digest = sha.hexdigest()
            target = store.audio / (digest + ".wav")
            # Existing content may be open in the worker on Windows.
            try:
                os.link(temp, target)
            except FileExistsError:
                pass
            job = store.submit(digest, language, speakers, frames, models.version)
            worker.wake.set()
            return job
        finally:
            temp.unlink(missing_ok=True)

    @app.get("/jobs/{job}")
    def status(job: str):
        return store.get(job)

    @app.get("/jobs/{job}/audio")
    def recording(job: str):
        return FileResponse(store.audio / (store.get(job)["audio_sha"] + ".wav"), media_type="audio/wav")

    @app.post("/jobs/{job}/cancel")
    def cancel(job: str):
        return store.change(job, "cancel")

    @app.post("/jobs/{job}/resume")
    def resume(job: str):
        result = store.change(job, "resume")
        worker.wake.set()
        return result

    @app.get("/jobs/{job}/segments")
    def segments(job: str, after: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=200)):
        return store.segments(job, after, limit)

    @app.get("/jobs/{job}/search")
    def search(job: str, q: str = Query(min_length=1, max_length=512), mode: str = "literal",
               limit: int = Query(10, ge=1, le=50)):
        if not q.strip() or "\x00" in q or mode not in {"literal", "semantic"}:
            raise HTTPException(422, "Provide search text and choose literal or semantic mode")
        vector = models.search([q])[0] if mode == "semantic" else None
        return store.search(job, q, limit, vector)

    @app.websocket("/jobs/{job}/events")
    async def events(socket: WebSocket, job: str, after: int = Query(0, ge=0)):
        if not same_origin(socket.headers):
            await socket.close(code=1008)
            return
        try:
            _, latest, _ = store.events(job, after)
        except KeyError:
            await socket.close(code=1008)
            return
        if after > latest:
            await socket.close(code=1008)
            return
        await socket.accept()
        try:
            while True:
                rows, latest, state = store.events(job, after)
                for row in rows:
                    await socket.send_json(row)
                    after = row["seq"]
                if after >= latest and state in TERMINAL:
                    await socket.close()
                    return
                if not rows:
                    # A disconnected, idle client should release its polling task.
                    try:
                        msg = await asyncio.wait_for(socket.receive(), timeout=0.15)
                        if msg["type"] == "websocket.disconnect":
                            return
                    except asyncio.TimeoutError:
                        pass
        except WebSocketDisconnect:
            return

    attach_editor(app, store)
    return app


def main():
    import uvicorn
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare").add_argument("data", type=Path)
    serve = commands.add_parser("serve")
    serve.add_argument("data", type=Path)
    serve.add_argument("state", type=Path)
    serve.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data, download=True, artifacts=service_assets())
    else:
        uvicorn.run(create_app(args.state, Models(args.data)), host="127.0.0.1", port=args.port,
                    timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()
