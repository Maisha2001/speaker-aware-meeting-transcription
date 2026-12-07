import hashlib
import json
import wave
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from meeting_transcript.asr import transcribe
from meeting_transcript.audio import RATE, windows
from meeting_transcript.cli import save
from meeting_transcript.corpus import sources, validate
from meeting_transcript.evaluation import counts, normalize, reference_words, wer


def audio(path, seconds, rate=RATE, channels=1):
    with wave.open(str(path), "wb") as out:
        out.setparams((channels, 2, rate, 0, "NONE", "uncompressed"))
        out.writeframes(np.zeros(round(seconds * rate) * channels, dtype="<i2").tobytes())
    return path


def test_context_and_tail_are_bounded(tmp_path):
    parts = list(windows(audio(tmp_path / "a.wav", 49)))
    assert [(w.offset, w.start, w.stop) for w in parts] == [(0, 0, 24), (21, 24, 48), (45, 48, 49)]
    assert [len(w.samples) // RATE for w in parts] == [27, 28, 4]
    assert all(w.samples.dtype == np.float32 for w in parts)


@pytest.mark.parametrize("seconds,rate,channels", [(0, RATE, 1), (1, 8000, 1), (1, RATE, 2)])
def test_unsupported_audio(tmp_path, seconds, rate, channels):
    with pytest.raises(ValueError):
        list(windows(audio(tmp_path / "a.wav", seconds, rate, channels)))


@pytest.mark.parametrize("core,context", [(0, 0), (25, 3), (1, -1)])
def test_invalid_window(core, context):
    with pytest.raises(ValueError):
        list(windows("unused.wav", core, context))


def test_truncated_audio(tmp_path):
    path = audio(tmp_path / "a.wav", 2)
    with path.open("r+b") as out:
        out.truncate(path.stat().st_size - 20)
    with pytest.raises(ValueError, match="Truncated"):
        list(windows(path))


class Decoder:
    def __init__(self, batches):
        self.batches = iter(batches)

    def transcribe(self, samples, **options):
        assert options["word_timestamps"] and options["vad_filter"]
        words = [SimpleNamespace(start=s, end=e, word=w, probability=0.8)
                 for s, e, w in next(self.batches)]
        return iter([SimpleNamespace(words=words)]), None


def test_boundary_midpoint_has_one_owner(tmp_path):
    model = Decoder([[(23, 25, "boundary"), (10, 11, "first")],
                     [(2, 4, "boundary"), (28, 29, "past end")]])
    out = transcribe(audio(tmp_path / "a.wav", 29), model)
    assert [w["text"] for w in out["words"]] == ["first", "boundary"]
    assert out["words"][1]["start"] == 23
    assert out["duration_seconds"] == 29


def test_silent_audio_keeps_denominator(tmp_path):
    out = transcribe(audio(tmp_path / "quiet.wav", 1), Decoder([[]]))
    assert out["words"] == [] and out["first_word_seconds"] is None
    assert out["duration_seconds"] == 1


def test_normalization():
    assert normalize(" WE’RE—here, co-op!  ２ ") == "we're here co op 2"


def test_reference_order_and_punctuation(tmp_path):
    path = tmp_path / "notes.zip"
    with ZipFile(path, "w") as zf:
        for speaker, start in zip("ABCD", [4, 1, 1, 3]):
            zf.writestr(f"words/M.{speaker}.words.xml",
                        f'<root><w starttime="{start}">{speaker}</w><w punc="true">.</w></root>')
    assert reference_words(path, "M") == ["B", "C", "D", "A"]


def test_wer_is_weighted_by_reference_words():
    a = counts(["the cat sat"], ["the cat"])
    b = counts(["blue"], ["green tea"])
    assert a["deletions"] == 1 and b["insertions"] == 1 and b["substitutions"] == 1
    assert wer({key: a[key] + b[key] for key in a}) == 3 / 4


def test_checked_artifacts(tmp_path):
    assert len(list(sources())) == 7
    assert all(len(d) == 64 for _, _, d in sources())
    path = tmp_path / "blob"
    path.write_bytes(b"fixture")
    validate(path, hashlib.sha256(b"fixture").hexdigest())
    with pytest.raises(ValueError, match="mismatch"):
        validate(path, "0" * 64)


def test_failed_output_preserves_previous_file(tmp_path):
    path = tmp_path / "out.json"
    save(path, {"ok": True})
    with pytest.raises(ValueError):
        save(path, {"bad": float("nan")})
    assert json.loads(path.read_text()) == {"ok": True}
    assert list(tmp_path.iterdir()) == [path]
