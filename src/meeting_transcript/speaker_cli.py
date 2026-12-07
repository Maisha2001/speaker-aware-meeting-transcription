import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import wave

from .audio import RATE
from .cli import save
from .corpus import ARCHIVE, MEETINGS, prepare
from .diar_eval import (error_rate, reference_turns, score, scoring_regions,
                        speaker_mapping, timed_reference, word_alignment)
from .diarization import SpeakerEncoder, Turn, align, channel_turns, merge, mono_turns
from .speaker_data import MODEL, MODEL_FILE, REVISION, speaker_sources


def duration(path):
    with wave.open(str(path), "rb") as stream:
        if stream.getframerate() != RATE:
            raise ValueError("Expected 16 kHz audio")
        return stream.getnframes() / RATE


def attribute(transcript, turns, seconds):
    if abs(transcript["duration_seconds"] - seconds) > 1 / RATE:
        raise ValueError("Transcript and recording durations differ")
    if any(w["end"] > seconds + 0.001 for w in transcript["words"]):
        raise ValueError("Transcript word exceeds recording duration")
    return {"duration_seconds": seconds, "turns": [asdict(t) for t in turns],
            "words": align(transcript["words"], turns)}


def evaluate(data, transcripts, output):
    prepare(data, download=False)
    prepare(data, download=False, artifacts=speaker_sources())
    init = perf_counter()
    encoder = SpeakerEncoder(data / MODEL_FILE)
    load_s = perf_counter() - init
    results = {}
    for meeting in MEETINGS:
        mixed = data / (meeting + ".Mix-Headset.wav")
        seconds = duration(mixed)
        transcript = json.loads((transcripts / (meeting + ".json")).read_text(encoding="utf-8"))
        started = perf_counter()
        mono = mono_turns(mixed, encoder, 4)
        mono_s = perf_counter() - started
        started = perf_counter()
        channels = channel_turns([data / f"{meeting}.Headset-{i}.wav" for i in range(4)])
        channel_s = perf_counter() - started
        one = merge(Turn(t.start, t.end, "S1") for t in mono)
        ref = reference_turns(data / ARCHIVE, meeting)
        ref_words = timed_reference(data / ARCHIVE, meeting)
        results[meeting] = {}
        for mode, turns, runtime in (("one_speaker", one, None), ("mono", mono, mono_s),
                                     ("headsets", channels, channel_s)):
            attributed = attribute(transcript, turns, seconds)
            save(output / f"{meeting}-{mode}.json", attributed)
            words = attributed["words"]
            mapping = speaker_mapping(list(scoring_regions(ref, turns, seconds, collar=0.25)))
            results[meeting][mode] = {
                "word_alignment": word_alignment(ref_words, words, mapping),
                "duration_seconds": seconds, "runtime_seconds": runtime, "turns": len(turns),
                "words": len(words), "words_with_primary": sum(w["speaker"] is not None for w in words),
                "words_with_overlap": sum(w["overlap"] for w in words),
                "collar_0": score(ref, turns, seconds, collar=0),
                "collar_0.25": score(ref, turns, seconds, collar=0.25),
            }
    pooled = {}
    for mode in ("one_speaker", "mono", "headsets"):
        pooled[mode] = {}
        for collar in ("collar_0", "collar_0.25"):
            pooled[mode][collar] = {}
            for region in ("all", "overlap", "other"):
                rows = [m[mode][collar][region] for m in results.values()]
                row = {k: sum(r[k] for r in rows) for k in rows[0] if k != "der"}
                row["der"] = error_rate(row)
                pooled[mode][collar][region] = row
    save(output / "evaluation.json", {"split": "development", "embedding_model": MODEL,
         "revision": REVISION, "known_speakers_mono": 4, "embedding_load_seconds": load_s,
         "meetings": results, "pooled": pooled})


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("prepare")
    fetch.add_argument("data", type=Path)
    ev = sub.add_parser("evaluate")
    for name in ("data", "transcripts", "output"):
        ev.add_argument(name, type=Path)
    one = sub.add_parser("attribute")
    for name in ("audio", "transcript", "output"):
        one.add_argument(name, type=Path)
    mode = one.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path)
    mode.add_argument("--headsets", type=Path, nargs="+")
    one.add_argument("--speakers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data, download=True, artifacts=speaker_sources())
    elif args.command == "evaluate":
        evaluate(args.data, args.transcripts, args.output)
    else:
        seconds = duration(args.audio)
        if args.headsets:
            if any(duration(path) != seconds for path in args.headsets):
                parser.error("All microphone tracks must match the mixed recording duration")
            turns = channel_turns(args.headsets)
        else:
            turns = mono_turns(args.audio, SpeakerEncoder(args.model), args.speakers)
        transcript = json.loads(args.transcript.read_text(encoding="utf-8"))
        save(args.output, attribute(transcript, turns, seconds))


if __name__ == "__main__":
    main()
