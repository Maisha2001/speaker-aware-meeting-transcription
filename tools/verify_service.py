"""Exercise the local HTTP and WebSocket service on the licensed AMI ES2002a recording."""
import argparse
import hashlib
import json
import multiprocessing
import platform
import socket
from contextlib import closing
from pathlib import Path
from time import perf_counter, sleep

import httpx
from websockets.sync.client import connect

from meeting_transcript.audio import CORE_SECONDS, RATE
from meeting_transcript.evaluation import counts, reference_words, wer
from meeting_transcript.search_encoder import REVISION


def serve(data, state, address_pipe):
    import uvicorn
    from meeting_transcript.service import create_app
    from meeting_transcript.service_worker import Models

    app = create_app(state, Models(data))
    with closing(socket.socket()) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(32)
        address_pipe.send(listener.getsockname()[1])
        address_pipe.close()
        uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[listener])


def launch(data, state, client):
    start = perf_counter()
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=serve, args=(data, state, sender))
    process.start()
    sender.close()
    try:
        with receiver:
            if not receiver.poll(90):
                raise TimeoutError("Service did not open a listener")
            port = receiver.recv()
        client.base_url = f"http://127.0.0.1:{port}"
        while perf_counter() - start < 90:
            if not process.is_alive():
                raise RuntimeError("Service exited during startup")
            try:
                if client.get("/openapi.json", timeout=0.5).status_code == 200:
                    return process, perf_counter() - start
            except httpx.TransportError:
                pass
            sleep(0.1)
        raise TimeoutError("Service startup timed out")
    except BaseException:
        stop(process)
        raise


def stop(process):
    if process is not None:
        if process.is_alive():
            process.kill()
        process.join(15)
        if process.is_alive():
            raise RuntimeError("Benchmark server did not exit")
        process.close()


def run(data, output):
    audio = data / "ES2002a.Mix-Headset.wav"
    manual = data / "ami_public_manual_1.6.2.zip"
    if not audio.is_file() or not manual.is_file():
        raise ValueError("Prepare the AMI development data and service models first")
    output.mkdir(parents=True, exist_ok=False)
    process = None
    with httpx.Client(trust_env=False, timeout=60) as client:
        try:
            process, startup = launch(data, output / "state", client)
            start = perf_counter()
            with audio.open("rb") as stream:
                job = client.post("/jobs?language=en&speakers=4", content=stream,
                                  headers={"Content-Type": "audio/wav"}).raise_for_status().json()
            route = "/jobs/" + job["id"]
            events = []
            cursor = 0
            first_text = None
            cancelled_at = killed_after = restart_time = None
            while True:
                address = f"ws://127.0.0.1:{client.base_url.port}{route}/events?after={cursor}"
                with connect(address, proxy=None) as ws:
                    while True:
                        event = json.loads(ws.recv(timeout=180))
                        assert event["seq"] > cursor
                        cursor = event["seq"]
                        events.append(event)
                        if event["kind"] == "window":
                            if first_text is None and event["segments"]:
                                first_text = perf_counter() - start
                            if cancelled_at is None and event["window"] >= 2:
                                state = client.post(route + "/cancel").raise_for_status().json()
                                assert state["state"] == "cancelled"
                                cancelled_at = state["next_window"]
                                sleep(0.35)
                                assert client.get(route).json()["next_window"] == cancelled_at
                                client.post(route + "/resume").raise_for_status()
                                break
                            if cancelled_at is not None and killed_after is None and event["window"] >= cancelled_at + 3:
                                killed_after = event["window"]
                                break
                        if event["kind"] == "failed":
                            raise RuntimeError(event["error"])
                        if event["kind"] == "completed":
                            break
                if events[-1]["kind"] == "completed":
                    break
                if killed_after is not None and restart_time is None:
                    stop(process)
                    process = None
                    process, restart_time = launch(data, output / "state", client)
            elapsed = perf_counter() - start
            state = client.get(route).raise_for_status().json()
            expected = (state["frames"] + RATE * CORE_SECONDS - 1) // (RATE * CORE_SECONDS)
            windows = [e for e in events if e["kind"] == "window"]
            assert [e["window"] for e in windows] == list(range(expected))
            starts = [e["next_window"] for e in events if e["kind"] == "started"]
            assert len(starts) == 3 and starts[:2] == [0, cancelled_at] and starts[2] > killed_after
            assert state["state"] == "completed" and state["next_window"] == expected
            assert sum(e["kind"] == "completed" for e in events) == 1
            segments = []
            page_after = 0
            while page := client.get(route + "/segments", params={"after": page_after, "limit": 50}).raise_for_status().json():
                segments.extend(page)
                page_after = page[-1]["id"]
            ids = [s["id"] for s in segments]
            assert ids == sorted(set(ids)) == [s["id"] for e in windows for s in e["segments"]]
            words = [w for s in segments for w in s["words"]]
            assert words and all("speaker" in w for w in words)
            score = counts(reference_words(manual, "ES2002a"), [w["text"] for w in words])
            searches = []
            for mode, query in (("literal", "remote control"), ("semantic", "a handheld device for changing television channels"),
                                ("semantic", "télécommande de télévision"), ("semantic", "mando a distancia para el televisor")):
                tick = perf_counter()
                hits = client.get(route + "/search", params={"q": query, "mode": mode, "limit": 5}).raise_for_status().json()
                latency = perf_counter() - tick
                match = next((rank for rank, h in enumerate(hits, 1) if "remote control" in h["text"].casefold()), None)
                searches.append({"mode": mode, "query": query, "hits": len(hits),
                                 "first_exact_english_phrase_rank": match, "seconds": round(latency, 4)})
            response = client.get(route + "/audio", headers={"Range": "bytes=0-31"}).raise_for_status()
            with audio.open("rb") as stream:
                assert response.status_code == 206 and response.content == stream.read(32)
            word_hash = hashlib.sha256(json.dumps(words, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            result = {"recording": "AMI ES2002a Mix-Headset", "platform": platform.system(), "cpu_arch": platform.machine(),
                      "python": platform.python_version(), "audio_sha256": state["audio_sha"], "pipeline": state["pipeline"],
                      "audio_seconds": state["frames"] / RATE, "language": "en", "known_speakers": 4,
                      "segments": len(segments), "words": len(words), "windows": len(windows), "events": len(events),
                      "window_seconds": CORE_SECONDS, "final_words_sha256": word_hash, "reference_score": {**score, "wer": wer(score)},
                      "attempt_start_windows": starts, "cancel_cursor": cancelled_at, "last_seen_window_before_kill": killed_after,
                      "startup_seconds": round(startup, 3), "restart_startup_seconds": round(restart_time, 3),
                      "first_streamed_text_seconds": round(first_text, 3), "upload_to_completion_seconds": round(elapsed, 3),
                      "search_revision": REVISION, "queries": searches, "range_read_verified": True}
            (output / "events.json").write_text(json.dumps(events), encoding="utf-8")
            (output / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return result
        finally:
            stop(process)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path, help="A new directory for the private service state and measurements")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output), indent=2))
