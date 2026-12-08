"""Evaluate the released models on one recording and constructed language switches."""
import argparse
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter
import wave
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from faster_whisper import WhisperModel
from jiwer import process_words

from meeting_transcript.adaptation_data import EVALUATION, TRAIN, inputs
from meeting_transcript.asr import transcribe
from meeting_transcript.audio import CORE_SECONDS, RATE
from meeting_transcript.corpus import AMI, ARCHIVE, MEETINGS, prepare
from meeting_transcript.diar_eval import reference_turns, score, scoring_regions, speaker_mapping, word_alignment
from meeting_transcript.diarization import SpeakerEncoder, Turn, align, mono_turns
from meeting_transcript.evaluation import counts, normalize, wer
from meeting_transcript.search_encoder import service_assets
from meeting_transcript.speaker_data import MODEL_FILE

MEETING = "ES2010a"
NAME = MEETING + ".Mix-Headset.wav"
DIGEST = "bd188f52a76a0eb2cf1036b3179fff8ed1d075e6f90bc4b0e035e069816ed180"
LOCALES = {"fr": "fr_fr", "es": "es_419"}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2)
        out.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reserve(rows):
    order = sorted(range(len(rows)), key=lambda i: hashlib.sha256(Path(rows[i]["path"]).name.encode()).digest())
    seen, selected = set(), []
    for idx in order:
        key = rows[idx]["id"]
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > 64:
            selected.append(idx)
        if len(selected) == 12:
            return selected
    raise ValueError("Expected at least 76 distinct prompts")


def rank_audio(path):
    rows = pq.read_table(path, columns=["id", "path"]).to_pylist()
    selected = reserve(rows)
    audio = {}
    base = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["audio"]):
        for i in selected:
            if base <= i < base + batch.num_rows:
                raw = batch.slice(i - base, 1).to_pylist()[0]["audio"]["bytes"]
                signal, rate = sf.read(io.BytesIO(raw), dtype="float32")
                if rate != RATE or signal.ndim != 1:
                    raise ValueError("Expected 16 kHz mono FLEURS audio")
                audio[i] = signal
        base += batch.num_rows
    return [(i, audio[i]) for i in selected]


def wave_file(path, signal):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes(np.rint(np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes())


def check_participants(archive):
    with ZipFile(archive) as z:
        meetings = ElementTree.fromstring(z.read("corpusResources/meetings.xml"))
    people = {m.get("observation"): {c.get("global_name") for c in m if c.get("global_name")}
              for m in meetings.iter("meeting")}
    prior = set.union(*(people[m] for m in MEETINGS + TRAIN + EVALUATION))
    if len(people[MEETING]) != 4 or people[MEETING] & prior:
        raise ValueError("Final AMI participants overlap an earlier split")


def predict(data, output):
    prepare(data, download=False, artifacts=service_assets())
    inputs(data, subset="eval")
    prepare(data, download=False, artifacts=[(NAME, AMI + "AMICorpusMirror/amicorpus/" + MEETING + "/audio/" + NAME, DIGEST)])
    check_participants(data / ARCHIVE)
    output.mkdir(parents=True, exist_ok=False)
    model = WhisperModel(str(data / "whisper-tiny"), device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
    speaker = SpeakerEncoder(data / MODEL_FILE)
    clean, rate = sf.read(data / NAME, dtype="float64")
    if rate != RATE or clean.ndim != 1:
        raise ValueError("Unsupported AMI file")
    noise = np.random.default_rng(824).standard_normal(clean.shape)
    noise *= np.sqrt(np.mean(clean**2) / (10 * np.mean(noise**2)))
    mixture = clean + noise
    wave_file(output / "noise.wav", mixture / max(1, np.max(np.abs(mixture))))
    for condition, path in (("clean", data / NAME), ("noise10", output / "noise.wav")):
        result = transcribe(path, model, "en")
        start = perf_counter()
        turns = mono_turns(path, speaker, 4)
        result["words"] = align(result["words"], turns)
        result["attribution_seconds"] = perf_counter() - start
        result["turns"] = [asdict(t) for t in turns]
        write_json(output / (condition + ".json"), result)
    ranked = {k: rank_audio(data / "adaptation" / (v + ".parquet")) for k, v in LOCALES.items()}
    pairs = []
    for i in range(12):
        first, second = ("fr", "es") if i % 2 == 0 else ("es", "fr")
        ia, a = ranked[first][i]
        ib, b = ranked[second][i]
        pair = output / f"pair-{i:02d}.wav"
        wave_file(pair, np.concatenate([a, np.zeros(RATE // 4), b]))
        pairs.append({"languages": [first, second], "indexes": [ia, ib], "boundary_s": len(a) / RATE + 0.125,
                      "asr": transcribe(pair, model, first)})
    write_json(output / "pairs.json", pairs)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.glob("*.json"))}
    write_json(output / "predictions.sha256.json", hashes)


def reference(archive):
    words = []
    with ZipFile(archive) as z:
        for speaker in "ABCD":
            previous = 0
            root = ElementTree.fromstring(z.read(f"words/{MEETING}.{speaker}.words.xml"))
            for w in root.findall("w"):
                if w.get("punc") == "true" or not normalize(w.text or ""):
                    continue
                start = float(w.get("starttime", w.get("endtime", previous)))
                end = float(w.get("endtime", start))
                words.append({"text": w.text, "speaker": speaker, "start": start, "end": end,
                              "timed": "starttime" in w.attrib and "endtime" in w.attrib})
                previous = end
    return sorted(words, key=lambda w: (w["start"], w["speaker"]))


def lexical(ref, hyp):
    row = counts(ref, hyp)
    return {**row, "wer": wer(row) if row["reference_words"] else None}


def near_boundary(word, duration):
    t = (word["start"] + word["end"]) / 2
    edge = round(t / CORE_SECONDS) * CORE_SECONDS
    return 0 < edge < duration and abs(edge - t) <= 1


def check_frozen(output):
    hashes = read(output / "predictions.sha256.json")
    if set(hashes) != {"clean.json", "noise10.json", "pairs.json"}:
        raise ValueError("Incomplete prediction set")
    for name, digest in hashes.items():
        if hashlib.sha256((output / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Predictions changed after freezing")
    return hashes


def evaluate(data, output):
    hashes = check_frozen(output)
    words = reference(data / ARCHIVE)
    truth = reference_turns(data / ARCHIVE, MEETING)
    report = {"meeting": MEETING, "audio_sha256": DIGEST, "seed": 824, "known_speakers": 4,
              "prediction_sha256": hashes, "untimed_reference_items": sum(not w["timed"] for w in words),
              "conditions": {}}
    for mode in ("clean", "noise10"):
        r = read(output / (mode + ".json"))
        duration = r["duration_seconds"]
        turns = [Turn(**x) for x in r["turns"]]
        mapping = speaker_mapping(list(scoring_regions(truth, turns, duration, 0.25)))
        boundary = lexical([w["text"] for w in words if near_boundary(w, duration)],
                           [w["text"] for w in r["words"] if near_boundary(w, duration)])
        report["conditions"][mode] = {
            "duration_s": duration, "wer": lexical([w["text"] for w in words], [w["text"] for w in r["words"]]),
            "collar_0": score(truth, turns, duration, 0), "collar_025": score(truth, turns, duration, 0.25),
            "matched_word_errors": word_alignment([w for w in words if w["timed"]], r["words"], mapping),
            "boundary_1s_each_side": boundary, "asr_first_word_s": r["first_word_seconds"],
            "asr_runtime_s": r["runtime_seconds"], "asr_rtf": r["real_time_factor"],
            "attribution_s": r["attribution_seconds"]}
    labels = {k: pq.read_table(data / "adaptation" / (v + ".parquet"), columns=["raw_transcription"]).column(0)
              for k, v in LOCALES.items()}
    buckets = {}
    for p in read(output / "pairs.json"):
        a, b = p["languages"]
        ia, ib = p["indexes"]
        ref = [labels[a][ia].as_py(), labels[b][ib].as_py()]
        hyp = p["asr"]["words"]
        first_side = [(w["start"] + w["end"]) / 2 < p["boundary_s"] for w in hyp]
        for key, refs, hyps in (("whole", ref, [w["text"] for w in hyp]),
                                ("first", ref[:1], [w["text"] for w, first in zip(hyp, first_side) if first]),
                                ("second", ref[1:], [w["text"] for w, first in zip(hyp, first_side) if not first])):
            row = counts(refs, hyps)
            total = buckets.setdefault(key, dict.fromkeys(row, 0))
            for k, v in row.items():
                total[k] += v
    report["constructed_switch"] = {k: {**v, "wer": wer(v)} for k, v in buckets.items()}
    report["switch_pairs"] = 12
    write_json(output / "report.json", report)


def confidence(data, output):
    check_frozen(output)
    ref = normalize(" ".join(w["text"] for w in reference(data / ARCHIVE)))
    report = {}
    for condition in ("clean", "noise10"):
        hypothesis = [(token, w["probability"]) for w in read(output / (condition + ".json"))["words"]
                      for token in normalize(w["text"]).split()]
        alignment = process_words(ref, " ".join(t for t, _ in hypothesis))
        correct = set()
        for chunk in alignment.alignments[0]:
            if chunk.type == "equal":
                correct.update(range(chunk.hyp_start_idx, chunk.hyp_end_idx))
        groups = {k: {"tokens": 0, "matched": 0} for k in ("below_050", "050_to_080", "at_least_080")}
        for i, (_, probability) in enumerate(hypothesis):
            key = "below_050" if probability < 0.5 else "050_to_080" if probability < 0.8 else "at_least_080"
            groups[key]["tokens"] += 1
            groups[key]["matched"] += int(i in correct)
        report[condition] = groups
    write_json(output / "confidence.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "predict", "score", "confidence"])
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.data, download=True, artifacts=[(NAME, AMI + "AMICorpusMirror/amicorpus/" + MEETING + "/audio/" + NAME, DIGEST)])
        prepare(args.data, download=True, artifacts=service_assets())
        inputs(args.data, download=True, subset="eval")
    elif args.action == "predict":
        predict(args.data, args.output)
    elif args.action == "score":
        evaluate(args.data, args.output)
    else:
        confidence(args.data, args.output)
