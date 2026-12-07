import wave
from zipfile import ZipFile

import numpy as np
import pytest

from meeting_transcript import diarization as diar
from meeting_transcript.diar_eval import reference_turns, score
from meeting_transcript.diarization import Turn, align, channel_turns, merge, mono_turns, track_levels
from meeting_transcript.speaker_cli import attribute
from meeting_transcript.speaker_data import speaker_sources


def wav(path, samples):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "uncompressed"))
        out.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return path


@pytest.mark.parametrize("start,end", [(1, 0), (-1, 2), (0, float("inf")), (0, float("nan"))])
def test_invalid_turn(start, end):
    with pytest.raises(ValueError):
        Turn(start, end, "A")


def test_merge_retains_concurrent_speakers():
    assert merge([Turn(1, 3, "A"), Turn(0, 2, "A"), Turn(2, 4, "B")]) == [
        Turn(0, 3, "A"), Turn(2, 4, "B")]


def test_word_over_two_sequential_speakers_is_not_overlap():
    word = {"start": 0.5, "end": 1.5, "text": "okay", "probability": 0.9}
    result, = align([word], [Turn(0, 1, "A"), Turn(1, 2, "B")])
    assert result == {**word, "speaker": None, "candidates": ["A", "B"], "overlap": False}


def test_overlap_primary_and_silence():
    words = [{"start": 0, "end": 1}, {"start": 2, "end": 3}]
    a, b = align(words, [Turn(0, 1, "A"), Turn(0.3, 1, "B")])
    assert a["speaker"] == "A" and a["candidates"] == ["A", "B"] and a["overlap"]
    assert b["speaker"] is None and not b["candidates"]


def test_mismatch_rejected():
    with pytest.raises(ValueError, match="durations"):
        attribute({"duration_seconds": 9, "words": []}, [], 8)
    with pytest.raises(ValueError, match="exceeds"):
        attribute({"duration_seconds": 8, "words": [{"start": 7, "end": 9}]}, [], 8)


def test_levels_weight_short_final_frame(tmp_path):
    p = wav(tmp_path / "a.wav", [3276] * 321)
    count, db = track_levels(p)
    assert count == 321 and len(db) == 2
    assert db == pytest.approx([-20, -20], abs=0.01)


def test_channel_bleed_filter_preserves_loud_overlap(tmp_path, monkeypatch):
    monkeypatch.setattr(diar, "speech_regions", lambda _: [Turn(0, 0.06, "speech")])
    a = wav(tmp_path / "a.wav", [4000] * 960)
    b = wav(tmp_path / "b.wav", [40] * 320 + [3500] * 640)
    result = channel_turns([a, b])
    assert result == [Turn(0, 0.06, "Mic1"), Turn(0.02, 0.06, "Mic2")]


def test_unsynchronized_tracks_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(diar, "speech_regions", lambda _: [])
    a = wav(tmp_path / "a.wav", [1] * 320)
    b = wav(tmp_path / "b.wav", [1] * 321)
    with pytest.raises(ValueError, match="length"):
        channel_turns([a, b])


def test_mono_clusters_across_separated_turns(tmp_path, monkeypatch):
    path = wav(tmp_path / "a.wav", [4] * 16000 + [-4] * 16000 + [4] * 16000)
    monkeypatch.setattr(diar, "speech_regions", lambda _: [
        Turn(0, 0.9, "speech"), Turn(1, 1.9, "speech"), Turn(2, 2.9, "speech")])
    def encoder(data):
        return np.array([1, 0]) if np.mean(data) > 0 else np.array([0, 1])
    result = mono_turns(path, encoder, 2)
    assert [t.speaker for t in result] == ["S1", "S2", "S1"]


def test_no_speech_no_cluster(tmp_path, monkeypatch):
    monkeypatch.setattr(diar, "speech_regions", lambda _: [])
    assert mono_turns(wav(tmp_path / "a.wav", [0] * 300), None, 2) == []


def test_der_permutation_and_joint_overlap():
    r = [Turn(0, 2, "A"), Turn(1, 3, "B")]
    h = [Turn(0, 2, "Y"), Turn(1, 3, "X")]
    rows = score(r, h, 3, collar=0)
    assert rows["all"]["der"] == 0
    assert rows["overlap"]["reference_speaker_s"] == 2


def test_der_components_and_excess_predictions():
    r = [Turn(0, 2, "A"), Turn(1, 3, "B")]
    h = [Turn(0, 4, "X")]
    row = score(r, h, 4, collar=0)["all"]
    assert row["reference_speaker_s"] == 4
    assert (row["miss_s"], row["false_alarm_s"], row["confusion_s"]) == (1, 1, 1)
    assert row["der"] == 0.75


def test_collar_excludes_union_of_boundaries():
    r = [Turn(1, 2, "A"), Turn(1.1, 2, "B")]
    row = score(r, [], 3, collar=0.25)["all"]
    assert row["scored_wall_s"] == pytest.approx(1.9)
    assert row["reference_speaker_s"] == pytest.approx(0.8)
    assert row["der"] == 1


def test_zero_reference_reports_false_alarm_seconds():
    row = score([], [Turn(0, 1, "X")], 2, collar=0)["all"]
    assert row["der"] is None and row["false_alarm_s"] == 1


def test_manual_segment_reference(tmp_path):
    z = tmp_path / "segments.zip"
    with ZipFile(z, "w") as archive:
        for s in "ABCD":
            archive.writestr(f"segments/M.{s}.segments.xml",
                             '<root><segment transcriber_start="1" transcriber_end="3"/></root>')
    assert reference_turns(z, "M") == [Turn(1, 3, s) for s in "ABCD"]


def test_speaker_artifact_manifest():
    inputs = list(speaker_sources())
    assert len(inputs) == 9 and len({name for name, _, _ in inputs}) == 9
    assert all(len(checksum) == 64 for _, _, checksum in inputs)


def test_word_alignment_reports_missed_primary_and_lexical_coverage():
    from meeting_transcript.diar_eval import word_alignment

    ref = [{"text": token, "start": i, "end": i + 1, "speaker": "A"}
           for i, token in enumerate(["good", "old", "news", "today"])]
    hyp = [{"text": token, "start": i + 0.1, "end": i + 1.1, "speaker": speaker}
           for i, (token, speaker) in enumerate([("Good!", "x"), ("new", "x"),
                                                 ("news", None), ("today", "y")])]
    result = word_alignment(ref, hyp, {"x": "A", "y": "B"})
    assert (result["reference_tokens"], result["equal_tokens"]) == (4, 3)
    assert (result["wrong_primary"], result["unassigned_primary"], result["correct_primary"]) == (1, 1, 1)
    assert result["start_absolute_error"]["median_s"] == pytest.approx(0.1)


def test_word_alignment_no_lexical_matches():
    from meeting_transcript.diar_eval import word_alignment

    result = word_alignment([{"text": "hello"}], [], {})
    assert result["equal_tokens"] == 0
    assert result["end_absolute_error"] == {"median_s": None, "p90_s": None}
