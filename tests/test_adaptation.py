import hashlib
from zipfile import ZipFile

import numpy as np
import pytest

from meeting_transcript.adaptation import decide
from meeting_transcript.adaptation_data import Clip, noisy, verify_groups, window_words


def test_noise_is_paired_by_clip_and_has_requested_snr():
    x = np.linspace(-0.2, 0.2, 16000, dtype=np.float32)
    clip = Clip("a", "en", x, "")
    out = noisy(clip)
    assert np.array_equal(out, noisy(clip))
    assert not np.array_equal(out, noisy(Clip("b", "en", x, "")))
    assert 10 * np.log10(np.mean(x*x) / np.mean((out - x)**2)) == pytest.approx(10, abs=1e-4)
    assert np.all(noisy(Clip("silent", "en", np.zeros_like(x), "")) == 0)


def test_sentence_order_and_missing_times(tmp_path):
    path = tmp_path / "ami.zip"
    with ZipFile(path, "w") as z:
        for speaker in "ABCD":
            words = {"A": '<w starttime="10" endtime="14">next</w><w>yes</w><w punc="true">.</w>',
                     "B": '<w starttime="1" endtime="2">start</w>'}.get(speaker, "")
            z.writestr(f"words/M.{speaker}.words.xml", f"<root>{words}</root>")
    assert window_words(path, "M") == {0: ["start"], 1: ["next", "yes"]}


def test_guard_detects_cross_meeting_participant(tmp_path):
    from meeting_transcript.adaptation_data import TRAIN, EVALUATION
    file = tmp_path / "ami.zip"
    contents = ""
    for name in TRAIN + EVALUATION:
        speakers = ["common", name + "B", name + "C", name + "D"]
        contents += f'<meeting observation="{name}">' + "".join(
            f'<speaker global_name="{s}"/>' for s in speakers) + "</meeting>"
    with ZipFile(file, "w") as z:
        z.writestr("corpusResources/meetings.xml", "<meetings>" + contents + "</meetings>")
    with pytest.raises(ValueError, match="share participants"):
        verify_groups(file)


def test_transfer_guard_uses_each_language_and_noise_condition():
    keys = [f"{l}/{c}" for l in ("en", "fr", "es") for c in ("noise10", "clean")]
    groups = {"base": {k: {"wer": 0.5} for k in keys}, "adapted": {k: {"wer": 0.49} for k in keys}}
    assert decide(groups) == "adapted"
    groups["adapted"]["fr/noise10"]["wer"] = 0.521
    assert decide(groups) == "base"
    groups["adapted"]["fr/noise10"]["wer"] = 0.51
    groups["adapted"]["en/clean"]["wer"] = 0.5
    assert decide(groups) == "base"


def test_packaged_adapter_matches_published_digest():
    import json
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    report = json.loads((repo / "results/adaptation.json").read_text())
    assert hashlib.sha256((repo / "checkpoints/meeting-r8.safetensors").read_bytes()).hexdigest() == report["adapter_sha256"]


def test_parallel_sentence_sampling_keeps_one_recording_per_prompt(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    sf = pytest.importorskip("soundfile")
    import io
    from meeting_transcript.adaptation_data import multilingual_clips

    stream = io.BytesIO()
    sf.write(stream, np.zeros(3200), 16000, format="WAV")
    rows = [{"id": i // 2, "path": f"/extracted/{i}.wav", "raw_transcription": str(i // 2),
             "audio": {"bytes": stream.getvalue()}} for i in range(8)]
    file = tmp_path / "part.parquet"
    pq.write_table(pa.Table.from_pylist(rows), file)
    clips = list(multilingual_clips(file, "fr_fr", limit=3))
    assert len({clip.reference for clip in clips}) == 3
    assert all(clip.language == "fr" and len(clip.audio) == 3200 for clip in clips)
    expected = {clip.key for clip in clips}
    pq.write_table(pa.Table.from_pylist(list(reversed(rows))), file)
    assert {clip.key for clip in multilingual_clips(file, "fr_fr", limit=3)} == expected
    with pytest.raises(ValueError, match="Insufficient"):
        list(multilingual_clips(file, "fr_fr", limit=5))
