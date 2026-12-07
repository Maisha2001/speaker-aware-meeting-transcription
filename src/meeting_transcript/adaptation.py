import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from .adaptation_data import (EVALUATION, LOCALES, inputs, meeting_clips, multilingual_clips,
                              noisy, verify_groups)
from .cli import save
from .corpus import ARCHIVE
from .evaluation import counts, wer


def decide(groups):
    base, candidate = groups["base"], groups["adapted"]
    return ("adapted" if all(candidate["en/" + c]["wer"] < base["en/" + c]["wer"]
                             for c in ("clean", "noise10"))
            and all(candidate[lang + "/" + c]["wer"] <= base[lang + "/" + c]["wer"] + 0.02
                    for lang in ("fr", "es") for c in ("clean", "noise10")) else "base")


def compare(data, original, adapted, output):
    from faster_whisper import WhisperModel

    output.mkdir(parents=True, exist_ok=False)
    groups = verify_groups(data / ARCHIVE)
    clips = list(meeting_clips(data, EVALUATION))
    for locale in LOCALES:
        clips.extend(multilingual_clips(data / "adaptation" / (locale + ".parquet"), locale))
    results = {}
    for name, path in (("base", original), ("adapted", adapted)):
        model = WhisperModel(str(path), device="cpu", cpu_threads=4, compute_type="int8",
                             local_files_only=True)
        rows = defaultdict(lambda: defaultdict(int))
        started = perf_counter()
        with (output / f"{name}.jsonl").open("x", encoding="utf-8") as log:
            for clip in clips:
                for condition, samples in (("clean", clip.audio), ("noise10", noisy(clip))):
                    parts, _ = model.transcribe(samples, language=clip.language, beam_size=1, temperature=0.,
                                                vad_filter=True, word_timestamps=True,
                                                condition_on_previous_text=False)
                    hypothesis = " ".join(w.word.strip() for segment in parts for w in (segment.words or []))
                    row = rows[clip.language + "/" + condition]
                    for key, value in counts([clip.reference], [hypothesis]).items():
                        row[key] += value
                    row["clips"] += 1
                    row["audio_seconds"] += len(samples) / 16000
                    log.write(json.dumps({"key": clip.key, "condition": condition, "language": clip.language,
                                          "reference": clip.reference, "hypothesis": hypothesis},
                                         ensure_ascii=False) + "\n")
        for row in rows.values():
            row["wer"] = wer(row)
        results[name] = dict(rows)
        save(output / f"{name}-runtime.json", {"wall_seconds": perf_counter() - started})
    sample_ids = "\n".join(c.key for c in clips).encode()
    save(output / "evaluation.json", {"split": "adaptation comparison", "groups": groups,
         "selected_keys_sha256": hashlib.sha256(sample_ids).hexdigest(), "conditions": results,
         "recommendation": decide(results)})


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").add_argument("data", type=Path)
    train = sub.add_parser("train")
    train.add_argument("data", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    export = sub.add_parser("export")
    export.add_argument("data", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--adapter", type=Path)
    ev = sub.add_parser("compare")
    for name in ("data", "base", "adapted", "output"):
        ev.add_argument(name, type=Path)
    a = parser.parse_args()
    if a.command == "prepare":
        inputs(a.data, download=True)
    elif a.command == "train":
        from .adapter_model import train
        inputs(a.data, subset="train")
        train(a.data, a.output, a.device)
    elif a.command == "export":
        from .adapter_model import export
        inputs(a.data, subset="model")
        export(a.data, a.output, a.adapter)
    else:
        inputs(a.data, subset="eval")
        compare(a.data, a.base, a.adapted, a.output)


if __name__ == "__main__":
    main()
