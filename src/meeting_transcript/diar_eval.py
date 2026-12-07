from collections import defaultdict
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from jiwer import process_words
import numpy as np

from .evaluation import normalize
from scipy.optimize import linear_sum_assignment

from .diarization import Turn, merge


def reference_turns(path, meeting):
    turns = []
    with ZipFile(path) as archive:
        for speaker in "ABCD":
            with archive.open(f"segments/{meeting}.{speaker}.segments.xml") as stream:
                root = ET.parse(stream).getroot()
            for node in root.findall("segment"):
                turns.append(Turn(float(node.attrib["transcriber_start"]),
                                  float(node.attrib["transcriber_end"]), speaker))
    return merge(turns)


def scoring_regions(reference, predicted, duration, collar):
    if duration <= 0 or collar < 0:
        raise ValueError("Duration must be positive and collar nonnegative")
    changes = defaultdict(list)
    changes[0.0] = []
    changes[duration] = []

    def interval(start, stop, layer, label):
        lo, hi = max(0.0, start), min(duration, stop)
        if hi > lo:
            changes[lo].append((layer, label, 1))
            changes[hi].append((layer, label, -1))

    for layer, turns in enumerate((reference, predicted)):
        for turn in merge(turns):
            interval(turn.start, turn.end, layer, turn.speaker)
            if layer == 0 and collar:
                for t in (turn.start, turn.end):
                    interval(t - collar, t + collar, 2, "excluded")
    active = [defaultdict(int) for _ in range(3)]
    previous = 0.0
    for t in sorted(changes):
        if t > previous and not active[2]:
            yield t - previous, tuple(active[0]), tuple(active[1])
        for layer, label, delta in changes[t]:
            active[layer][label] += delta
            if active[layer][label] == 0:
                del active[layer][label]
        previous = t


def speaker_mapping(regions):
    names = sorted({s for _, ref, _ in regions for s in ref})
    systems = sorted({s for _, _, hyp in regions for s in hyp})
    ri = {s: i for i, s in enumerate(names)}
    hi = {s: i for i, s in enumerate(systems)}
    weights = np.zeros((len(names), len(systems)))
    for seconds, ref, hyp in regions:
        for r in ref:
            for h in hyp:
                weights[ri[r], hi[h]] += seconds
    rr, hh = linear_sum_assignment(weights, maximize=True)
    return {systems[j]: names[i] for i, j in zip(rr, hh)}


def score(reference, predicted, duration, collar=0.25):
    regions = list(scoring_regions(reference, predicted, duration, collar))
    mapping = speaker_mapping(regions)
    rows = {key: dict.fromkeys(("reference_speaker_s", "miss_s", "false_alarm_s", "confusion_s",
                               "scored_wall_s"), 0.0) for key in ("all", "overlap", "other")}
    for seconds, ref, hyp in regions:
        matched = sum(mapping.get(h) in ref for h in hyp)
        for key in ("all", "overlap" if len(ref) >= 2 else "other"):
            row = rows[key]
            row["reference_speaker_s"] += seconds * len(ref)
            row["miss_s"] += seconds * max(len(ref) - len(hyp), 0)
            row["false_alarm_s"] += seconds * max(len(hyp) - len(ref), 0)
            row["confusion_s"] += seconds * (min(len(ref), len(hyp)) - matched)
            row["scored_wall_s"] += seconds
    for row in rows.values():
        row["der"] = error_rate(row)
    return rows


def error_rate(row):
    denom = row["reference_speaker_s"]
    return (row["miss_s"] + row["false_alarm_s"] + row["confusion_s"]) / denom if denom else None

def timed_reference(archive, meeting):
    words = []
    with ZipFile(archive) as zf:
        for speaker in "ABCD":
            with zf.open(f"words/{meeting}.{speaker}.words.xml") as stream:
                root = ET.parse(stream).getroot()
            for node in root.findall("w"):
                if node.get("punc") != "true" and normalize(node.text or ""):
                    words.append({"start": float(node.attrib["starttime"]),
                                  "end": float(node.attrib["endtime"]),
                                  "text": node.text, "speaker": speaker})
    return sorted(words, key=lambda w: (w["start"], w["speaker"]))


def word_alignment(reference, predicted, mapping):
    """Time and speaker errors conditional on exact tokens in the lexical edit alignment."""
    def expand(words):
        return [(token, w) for w in words for token in normalize(w["text"]).split()]

    ref = expand(reference)
    hyp = expand(predicted)
    lexical = process_words(" ".join(t for t, _ in ref), " ".join(t for t, _ in hyp))
    start_errors, end_errors = [], []
    wrong = missing = 0
    for chunk in lexical.alignments[0]:
        if chunk.type != "equal":
            continue
        for (_, r), (_, h) in zip(ref[chunk.ref_start_idx:chunk.ref_end_idx],
                                  hyp[chunk.hyp_start_idx:chunk.hyp_end_idx], strict=True):
            start_errors.append(abs(r["start"] - h["start"]))
            end_errors.append(abs(r["end"] - h["end"]))
            if h["speaker"] is None:
                missing += 1
            elif mapping.get(h["speaker"]) != r["speaker"]:
                wrong += 1
    def quantiles(values):
        if not values:
            return {"median_s": None, "p90_s": None}
        return {"median_s": float(np.median(values)), "p90_s": float(np.quantile(values, 0.9))}

    return {"reference_tokens": len(ref), "equal_tokens": len(start_errors),
            "wrong_primary": wrong, "unassigned_primary": missing,
            "correct_primary": len(start_errors) - wrong - missing,
            "start_absolute_error": quantiles(start_errors), "end_absolute_error": quantiles(end_errors)}
