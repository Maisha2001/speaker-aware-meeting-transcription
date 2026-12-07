import argparse
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

from faster_whisper import WhisperModel

from .asr import transcribe
from .corpus import ARCHIVE, MEETINGS, MODEL_ID, REVISION, prepare
from .evaluation import counts, reference_words, wer


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(value, out, indent=2, ensure_ascii=False, allow_nan=False)
            out.write("\n")
        except BaseException:
            out.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("prepare")
    fetch.add_argument("data", type=Path)
    one = commands.add_parser("transcribe")
    one.add_argument("audio", type=Path)
    one.add_argument("model", type=Path)
    one.add_argument("output", type=Path)
    one.add_argument("--language", default="en")
    benchmark = commands.add_parser("evaluate")
    benchmark.add_argument("data", type=Path)
    benchmark.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data, download=True)
        return
    if args.command == "evaluate":
        prepare(args.data, download=False)
    started = perf_counter()
    model_path = args.model if args.command == "transcribe" else args.data / "whisper-tiny"
    model = WhisperModel(str(model_path), device="cpu", compute_type="int8", cpu_threads=4,
                         local_files_only=True)
    load_seconds = perf_counter() - started
    if args.command == "transcribe":
        save(args.output, transcribe(args.audio, model, args.language))
        return
    rows = {}
    for meeting in MEETINGS:
        transcript = transcribe(args.data / (meeting + ".Mix-Headset.wav"), model)
        save(args.output / (meeting + ".json"), transcript)
        ref = reference_words(args.data / ARCHIVE, meeting)
        row = counts(ref, [word["text"] for word in transcript["words"]])
        rows[meeting] = {**row, "wer": wer(row), **{k: v for k, v in transcript.items() if k != "words"}}
    totals = {k: sum(row[k] for row in rows.values()) for k in
              ("reference_words", "substitutions", "deletions", "insertions", "correct")}
    save(args.output / "evaluation.json", {"model": MODEL_ID, "revision": REVISION,
         "split": "development", "device": "CPU int8 / 4 threads", "load_seconds": load_seconds,
         "meetings": rows, "total": {**totals, "wer": wer(totals)}})


if __name__ == "__main__":
    main()
