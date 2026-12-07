import numpy as np
import pytest

from meeting_transcript.audio import CORE_SECONDS, RATE
from meeting_transcript.job_store import Interrupted, Store


def add(store, tag="a", windows=2):
    return store.submit(tag, "en", 4, RATE * CORE_SECONDS * windows, "p")["id"]


def segment(text, start=0):
    words = [{"start": start, "end": start + 1, "text": text}]
    return {**words[0], "words": words}


def test_failed_batch_rolls_back_cursor_fts_and_event(tmp_path):
    store = Store(tmp_path)
    job = add(store)
    gen = store.claim()["generation"]
    with pytest.raises(ValueError):
        store.checkpoint(job, gen, 0, [segment("first"), segment("second")], [[1, 0]])
    assert store.get(job)["next_window"] == 0
    assert store.segments(job) == store.search(job, "first", 2) == []
    assert [e["kind"] for e in store.events(job, 0)[0]] == ["queued", "started"]


def test_cancel_resume_and_reclaim_fence_old_attempts(tmp_path):
    store = Store(tmp_path)
    job = add(store)
    first = store.claim()["generation"]
    store.checkpoint(job, first, 0, [], [])
    assert store.change(job, "cancel")["next_window"] == 1
    assert store.change(job, "cancel")["state"] == "cancelled"
    store.change(job, "resume")
    second = store.claim()["generation"]
    reopened = Store(tmp_path)
    third = reopened.claim()["generation"]
    for stale in (first, second):
        with pytest.raises(Interrupted):
            reopened.checkpoint(job, stale, 1, [], [])
        reopened.fail(job, stale, "late error")
    with pytest.raises(Interrupted):
        reopened.checkpoint(job, third, 0, [], [])
    with pytest.raises(ValueError, match="Incomplete"):
        reopened.finish(job, third, [])
    reopened.checkpoint(job, third, 1, [], [])
    reopened.finish(job, third, [])
    assert reopened.change(job, "cancel")["state"] == "completed"
    assert reopened.claim() is None


def test_segments_and_search_are_scoped_to_recording(tmp_path):
    store = Store(tmp_path)
    first = add(store, "A", 1)
    other = add(store, "B", 1)
    for job, texts in [(first, ["red coffee", "green tea"]), (other, ["red coffee"])]:
        gen = store.claim()["generation"]
        store.checkpoint(job, gen, 0, [segment(t, i) for i, t in enumerate(texts)], [[1, 0], [0, 1]][:len(texts)])
        store.finish(job, gen, [(s["id"], s["words"]) for s in store.segments(job)])
    a, b = store.segments(first)
    assert store.segments(first, a["id"], 1) == [b]
    assert store.search(first, "red coffee", 4) == [a]
    assert store.search(first, 'red" OR "tea', 4) == []
    hits = store.search(first, "té", 1, np.asarray([0.0, 1.0]))
    assert [(h["id"], h["cosine"]) for h in hits] == [(b["id"], 1.0)]


def test_replay_is_paginated_and_idempotent(tmp_path):
    store = Store(tmp_path)
    job = add(store, windows=101)
    assert add(store, windows=101) == job
    gen = store.claim()["generation"]
    for idx in range(101):
        store.checkpoint(job, gen, idx, [], [])
    store.finish(job, gen, [])
    page, latest, state = store.events(job, 0)
    tail, same_latest, _ = store.events(job, page[-1]["seq"])
    assert len(page) == 100 and len(tail) == 4 and same_latest == latest
    assert state == "completed" and tail[-1]["speakers_final"]
    assert store.events(job, latest)[0] == []


def test_failure_can_be_retried_and_job_options_are_distinct(tmp_path):
    store = Store(tmp_path)
    job = add(store)
    gen = store.claim()["generation"]
    store.fail(job, gen, "temporary issue")
    assert store.get(job)["error"] == "temporary issue"
    assert store.change(job, "resume")["error"] is None
    assert store.submit("a", "fr", 4, 20, "p")["id"] != job
    assert store.submit("a", "en", 2, 20, "p")["id"] != job
    assert store.submit("a", "en", 4, 20, "p2")["id"] != job


def test_final_labels_and_completed_event_commit_together(tmp_path):
    store = Store(tmp_path)
    job = add(store, windows=1)
    gen = store.claim()["generation"]
    store.checkpoint(job, gen, 0, [segment("one"), segment("two", 8)], [[1], [1]])
    a, b = store.segments(job)
    labelled = (a["id"], [{**a["words"][0], "speaker": "S1"}])
    for bad in ([labelled], [labelled, labelled]):
        with pytest.raises(ValueError, match="Incomplete segment"):
            store.finish(job, gen, bad)
        assert store.segments(job) == [a, b] and store.get(job)["state"] == "running"
        assert store.events(job, 0)[0][-1]["kind"] == "window"
    store.finish(job, gen, [labelled, (b["id"], [{**b["words"][0], "speaker": "S2"}])])
    assert [s["words"][0]["speaker"] for s in store.segments(job)] == ["S1", "S2"]
