import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from meeting_transcript.job_store import Store
from meeting_transcript.service import create_app
from test_service import FixtureModels, submit, wav


def complete(client):
    job = submit(client, wav()).json()["id"]
    with client.websocket_connect("ws://127.0.0.1/jobs/" + job + "/events") as stream:
        while stream.receive_json()["kind"] != "completed":
            pass
    row = client.get("/jobs/" + job + "/segments").json()[0]
    return job, row


def test_corrections_survive_restart_preserve_raw_and_reject_stale_writes(tmp_path):
    with TestClient(create_app(tmp_path, FixtureModels()), base_url="http://127.0.0.1") as client:
        job, raw = complete(client)
        url = f"/jobs/{job}/segments/{raw['id']}/correction"
        assert client.put(url, json={"revision": 0, "speaker": " Editor ", "text": " Corrected "}).json() == {
            "segment_id": raw["id"], "revision": 1, "speaker": "Editor", "text": "Corrected"}
        assert client.put(url, json={"revision": 0, "text": "stale"}).status_code == 409
        assert client.put(url, json={"revision": 1, "text": " "}).status_code == 422
        assert client.put(url, json={"revision": 1, "text": "a" * 4001}).status_code == 422
        assert client.get("/jobs/" + job + "/segments").json() == [raw]
    with TestClient(create_app(tmp_path, FixtureModels()), base_url="http://127.0.0.1") as client:
        assert client.get(f"/jobs/{job}/corrections").json()[0]["text"] == "Corrected"
        assert client.put(url, json={"revision": 1, "text": None, "speaker": None}).json()["revision"] == 2
        assert client.put(url, json={"revision": 1, "text": "lost"}).status_code == 409


def test_edit_requires_completed_job_and_matching_segment(tmp_path):
    with TestClient(create_app(tmp_path, FixtureModels()), base_url="http://127.0.0.1") as client:
        job, raw = complete(client)
        assert client.put(f"/jobs/{job}/segments/9999/correction", json={"revision": 0}).status_code == 404
        db = Store(tmp_path)
        other = db.submit("fixture", "fr", 1, 16000, "other")["id"]
        db.change(other, "cancel")
        assert client.put(f"/jobs/{other}/segments/{raw['id']}/correction", json={"revision": 0}).status_code == 409
        assert client.get("/").status_code == 200
        assert "Segment editor" in client.get("/").text
        assert client.get("/assets/editor.js").status_code == 200
        assert client.get("/assets/editor.css").status_code == 200
