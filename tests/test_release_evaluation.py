import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("soundfile")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("evaluate_release", ROOT / "tools/evaluate_release.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_reserved_prompts_are_distinct_and_order_independent():
    rows = [{"id": i // 2, "path": f"lang/{i:04}.wav"} for i in range(180)]
    selected = [rows[i] for i in module.reserve(rows)]
    assert len({r["id"] for r in selected}) == 12
    backwards = list(reversed(rows))
    assert [backwards[i] for i in module.reserve(backwards)] == selected
    import hashlib
    ranked = sorted(rows, key=lambda row: hashlib.sha256(Path(row["path"]).name.encode()).digest())
    prior = list(dict.fromkeys(r["id"] for r in ranked))[:64]
    assert set(prior).isdisjoint(r["id"] for r in selected)


def test_boundary_regions_exclude_recording_endpoints():
    for start, expected in [(0.0, False), (22.9, False), (23.0, True), (24.0, True),
                            (25.0, True), (25.1, False), (48.0, False)]:
        assert module.near_boundary({"start": start, "end": start}, 48.0) == expected


def test_confidence_counts_and_switch_denominators_match_scorecard():
    report = json.loads((ROOT / "results/final-evaluation.json").read_text())
    for mode, record in report["conditions"].items():
        bins = report["confidence_bins"][mode].values()
        wer = record["wer"]
        assert sum(b["tokens"] for b in bins) == wer["correct"] + wer["substitutions"] + wer["insertions"]
        assert sum(b["matched"] for b in bins) == wer["correct"]
    switch = report["constructed_switch"]
    assert switch["first"]["reference_words"] + switch["second"]["reference_words"] == switch["whole"]["reference_words"]
