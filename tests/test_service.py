import io
import wave
from threading import Event

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from meeting_transcript.audio import RATE, windows
from meeting_transcript.diarization import Turn
from meeting_transcript.service import create_app
from meeting_transcript.service_worker import split_segments


def wav(seconds=1, rate=RATE):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(np.arange(rate * seconds, dtype="<i2").tobytes())
    return buf.getvalue()


class FixtureModels:
    version = "test-v1"

    def __init__(self):
        self.entered = Event()
        self.release = Event()
        self.calls = []

    def words(self, window, language):
        self.calls.append(window.start)
        if window.start == 24 and not self.entered.is_set():
            self.entered.set()
            assert self.release.wait(8)
        return [{"text": "hello", "start": window.start, "end": window.start + 0.2}]

    def search(self, texts):
        return [np.array([1.0, 0.0], dtype=np.float32) for _ in texts]

    def turns(self, path, speakers, check):
        check()
        return [Turn(0, 60, "S1")]


def submit(client, content, route="/jobs"):
    return client.post(route, content=content, headers={"content-type": "audio/wav"})


def test_stream_cancel_in_flight_resume_and_reconnect(tmp_path):
    models = FixtureModels()
    with TestClient(create_app(tmp_path, models), base_url="http://127.0.0.1") as client:
        raw = wav(25)
        job = submit(client, raw).json()["id"]
        url = "/jobs/" + job
        try:
            assert models.entered.wait(8)
            with client.websocket_connect("ws://127.0.0.1" + url + "/events") as ws:
                assert [ws.receive_json()["kind"] for _ in range(2)] == ["queued", "started"]
                first = ws.receive_json()
                assert first["window"] == 0 and first["segments"][0]["text"] == "hello"
                assert client.post(url + "/cancel").json()["next_window"] == 1
                cancelled = ws.receive_json()
                assert cancelled["kind"] == "cancelled"
            assert submit(client, raw).json()["state"] == "cancelled"
            assert client.post(url + "/resume").json()["state"] == "queued"
        finally:
            models.release.set()
        with client.websocket_connect("ws://127.0.0.1" + url + "/events?after=" + str(cancelled["seq"])) as ws:
            events = [ws.receive_json() for _ in range(4)]
            assert [e["kind"] for e in events] == ["queued", "started", "window", "completed"]
            assert events[1]["next_window"] == events[2]["window"] == 1
            assert events[-1]["speakers_final"]
        assert models.calls == [0, 24, 24]
        assert client.get(url).json()["state"] == "completed"
        rows = client.get(url + "/segments").json()
        assert len(rows) == 2 and all(s["words"][0]["speaker"] == "S1" for s in rows)
        assert rows == client.get(url + "/search?q=hello").json()
        assert client.get(url + "/search?q=bonjour&mode=semantic").json()[0]["cosine"] == 1
        assert client.get(url + "/audio", headers={"Range": "bytes=0-7"}).content == raw[:8]
        assert submit(client, raw).json()["id"] == job


def test_upload_and_search_validation(tmp_path):
    with TestClient(create_app(tmp_path, FixtureModels()), base_url="http://127.0.0.1") as client:
        assert client.post("/jobs", content=b"x").status_code == 415
        for malformed in (b"bad", wav(rate=8000), wav()[:-4], wav(seconds=0)):
            assert submit(client, malformed).status_code == 422
        assert submit(client, wav(), "/jobs?language=invalid").status_code == 422
        assert submit(client, wav(), "/jobs?speakers=0").status_code == 422
        assert client.get("/jobs/missing").status_code == 404
        assert client.get("/jobs/missing/search?q=%00").status_code == 422
        assert client.get("/jobs/missing/search?q=%20").status_code == 422
        assert client.get("/jobs/missing/search?q=a&mode=bad").status_code == 422
        assert not list((tmp_path / "audio").glob("*.partial"))


def test_host_origin_and_replay_controls(tmp_path):
    with TestClient(create_app(tmp_path, FixtureModels()), base_url="http://localhost") as client:
        assert client.get("/docs", headers={"Host": "external.example"}).status_code == 400
        assert client.get("/docs", headers={"Origin": "https://external.example"}).status_code == 403
        assert client.get("/docs", headers={"Origin": "http://localhost"}).status_code == 200
        job = submit(client, wav()).json()["id"]
        for tail, headers in ((job + "/events?after=999", {}), ("missing/events", {}),
                              (job + "/events", {"Origin": "http://other.example"})):
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect("ws://localhost/jobs/" + tail, headers=headers):
                    pass


def test_direct_seek_matches_original_context(tmp_path):
    path = tmp_path / "input.wav"
    path.write_bytes(wav(26))
    full = list(windows(path))
    resumed, = windows(path, start_window=1)
    assert (resumed.offset, resumed.start, resumed.stop) == (21, 24, 26)
    np.testing.assert_array_equal(resumed.samples, full[1].samples)
    assert list(windows(path, start_window=2)) == []
    with pytest.raises(ValueError):
        list(windows(path, start_window=3))


def test_segment_boundaries_retain_every_word():
    words = [{"text": "a", "start": i / 10, "end": (i + 1) / 10} for i in range(34)]
    words.append({"text": "b", "start": 6, "end": 7})
    groups = split_segments(words)
    assert [len(g["words"]) for g in groups] == [32, 2, 1]
    assert [w for g in groups for w in g["words"]] == words
