"""Pinned speech inputs and recording-disjoint adaptation splits."""

import hashlib
import io
import json
import wave
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from .audio import RATE
from .corpus import AMI, ARCHIVE, prepare
from .evaluation import normalize

TRAIN = ("ES2005a", "ES2006a")
EVALUATION = ("ES2007a", "ES2008a")
LOCALES = {"fr_fr": "fr", "es_419": "es"}
SEED = 824
WINDOW = 12
CHECKPOINT_REVISION = "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"


@dataclass
class Clip:
    key: str
    language: str
    audio: np.ndarray
    reference: str


def inputs(data, *, download=False, subset="all"):
    manifest = json.loads(files(__package__).joinpath("adaptation_sources.json").read_text())
    items = [(ARCHIVE, AMI + "AMICorpusAnnotations/" + ARCHIVE,
              "b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d")]
    for name, details in manifest.items():
        is_model = name.startswith("whisper/")
        is_train = name.partition(".")[0] in TRAIN
        if subset == "model" and not is_model:
            continue
        if subset == "train" and not (is_model or is_train):
            continue
        if subset == "eval" and (is_model or is_train):
            continue
        items.append(("adaptation/" + name, details["url"], details["sha256"]))
    prepare(data, download=download, artifacts=items if subset != "model" else items[1:])


def verify_groups(archive):
    with ZipFile(archive) as zf:
        root = ET.fromstring(zf.read("corpusResources/meetings.xml"))
    groups = {m.get("observation"): {s.attrib["global_name"] for s in m if "global_name" in s.attrib}
              for m in root.iter("meeting") if m.get("observation") in TRAIN + EVALUATION}
    if set(groups) != set(TRAIN + EVALUATION) or any(len(v) != 4 for v in groups.values()):
        raise ValueError("Incomplete AMI participant metadata")
    train = set.union(*(groups[m] for m in TRAIN))
    held = set.union(*(groups[m] for m in EVALUATION))
    if train & held:
        raise ValueError("Training and evaluation share participants")
    return {"train_participants": len(train), "evaluation_participants": len(held),
            "shared_participants": 0}


def window_words(archive, meeting):
    # Untimed lexical items remain in the denominator at the preceding same-speaker boundary.
    timed = []
    with ZipFile(archive) as z:
        for speaker in "ABCD":
            root = ET.fromstring(z.read(f"words/{meeting}.{speaker}.words.xml"))
            previous = 0.0
            for word in root.findall("w"):
                if word.get("punc") == "true" or not normalize(word.text or ""):
                    continue
                left = float(word.get("starttime", word.get("endtime", previous)))
                right = float(word.get("endtime", left))
                timed.append((left, speaker, (left + right) / 2, word.text))
                previous = right
    result = {}
    for _, _, midpoint, text in sorted(timed, key=lambda item: item[:2]):
        result.setdefault(int(midpoint // WINDOW), []).append(text)
    return result


def meeting_clips(data, meetings):
    for meeting in meetings:
        grouped = window_words(data / ARCHIVE, meeting)
        with wave.open(str(data / "adaptation" / (meeting + ".Mix-Headset.wav")), "rb") as stream:
            if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (RATE, 1, 2):
                raise ValueError("Unexpected AMI audio format")
            for i, start in enumerate(range(0, stream.getnframes(), WINDOW * RATE)):
                raw = stream.readframes(WINDOW * RATE)
                audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
                yield Clip(f"{meeting}/{start}", "en", audio, " ".join(grouped.pop(i, [])))
        if grouped:
            raise ValueError("Reference word outside meeting audio")


def multilingual_clips(path, locale, limit=64):
    import pyarrow.parquet as pq
    import soundfile as sf

    # Select by path and sentence ID before decoding audio or looking at text.
    key_columns = pq.read_table(path, columns=["id", "path"]).to_pylist()
    ranked = sorted(enumerate(key_columns), key=lambda pair: hashlib.sha256(
        Path(pair[1]["path"]).name.encode()).digest())
    selected, prompts = set(), set()
    for index, row in ranked:
        if row["id"] in prompts:
            continue
        selected.add(index)
        prompts.add(row["id"])
        if len(selected) == limit:
            break
    if len(selected) != limit:
        raise ValueError("Insufficient distinct FLEURS validation prompts")
    reader = pq.ParquetFile(path)
    offset = 0
    for batch in reader.iter_batches(batch_size=16, columns=["path", "audio", "raw_transcription"]):
        for i in range(batch.num_rows):
            if offset + i not in selected:
                continue
            row = batch.slice(i, 1).to_pylist()[0]
            audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if rate != RATE or audio.ndim != 1 or not len(audio):
                raise ValueError("Unsupported FLEURS sample")
            yield Clip(locale + "/" + Path(row["path"]).name, LOCALES[locale], audio,
                       row["raw_transcription"])
        offset += batch.num_rows


def noisy(clip, db=10):
    seed = int.from_bytes(hashlib.sha256((str(SEED) + "/" + clip.key).encode()).digest()[:8], "little")
    signal = clip.audio.astype(np.float64)
    white = np.random.default_rng(seed).normal(size=len(signal))
    noise_rms = np.sqrt(np.mean(white ** 2))
    signal_rms = np.sqrt(np.mean(signal ** 2))
    mix = signal + white * (signal_rms / (noise_rms * 10 ** (db / 20)))
    return (mix / max(1., np.abs(mix).max())).astype(np.float32)


def training_examples(data):
    return [c for c in meeting_clips(data, TRAIN) if len(normalize(c.reference).split()) >= 2]
