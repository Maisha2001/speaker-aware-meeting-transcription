import math
import wave
from collections import defaultdict
from dataclasses import dataclass

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
from faster_whisper.vad import VadOptions, get_speech_timestamps
from scipy.cluster.hierarchy import cut_tree, linkage

from .audio import RATE, windows


@dataclass(frozen=True, order=True)
class Turn:
    start: float
    end: float
    speaker: str

    def __post_init__(self):
        if not (math.isfinite(self.end) and 0 <= self.start < self.end) or not self.speaker:
            raise ValueError("A turn needs a speaker and finite, increasing times")


def merge(turns):
    """Union touching intervals independently for each speaker."""
    groups = defaultdict(list)
    for turn in sorted(turns):
        group = groups[turn.speaker]
        if group and turn.start <= group[-1].end + 1e-8:
            previous = group.pop()
            turn = Turn(previous.start, max(previous.end, turn.end), turn.speaker)
        group.append(turn)
    return sorted(turn for group in groups.values() for turn in group)


def speech_regions(path, *, check=None):
    turns = []
    options = VadOptions(threshold=0.5, min_speech_duration_ms=100, min_silence_duration_ms=200,
                         speech_pad_ms=40)
    for w in windows(path):
        if check is not None:
            check()
        for speech in get_speech_timestamps(w.samples, options, sampling_rate=RATE):
            lo = max(w.start, w.offset + speech["start"] / RATE)
            hi = min(w.stop, w.offset + speech["end"] / RATE)
            if lo < hi:
                turns.append(Turn(lo, hi, "speech"))
    return merge(turns)


class SpeakerEncoder:
    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.options = knf.FbankOptions()
        self.options.frame_opts.dither = 0
        self.options.mel_opts.num_bins = 80

    def __call__(self, pcm):
        if not len(pcm):
            raise ValueError("Empty speaker excerpt")
        if len(pcm) < RATE:
            pcm = np.pad(pcm, (0, RATE - len(pcm)), mode="wrap")
        bank = knf.OnlineFbank(self.options)
        bank.accept_waveform(RATE, pcm.astype(np.float32).tolist())
        feats = np.stack([bank.get_frame(i) for i in range(bank.num_frames_ready)])
        feats -= feats.mean(axis=0)
        vector = self.session.run(["embs"], {"feats": feats[None]})[0][0]
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Invalid speaker embedding")
        return vector / norm


def mono_turns(path, encoder, speakers, *, check=None):
    if speakers < 1:
        raise ValueError("Expected a positive speaker count")
    cores, vectors = [], []
    regions = speech_regions(path) if check is None else speech_regions(path, check=check)
    with wave.open(str(path), "rb") as stream:
        for region in regions:
            left, right = round(region.start * RATE), round(region.end * RATE)
            for start in range(left, right, RATE):
                stop = min(start + RATE, right)
                center = (start + stop) // 2
                sample_start = max(left, min(center - RATE, right - 2 * RATE))
                stream.setpos(sample_start)
                raw = stream.readframes(min(right - sample_start, 2 * RATE))
                vectors.append(encoder(np.frombuffer(raw, dtype="<i2")))
                cores.append((start / RATE, stop / RATE))
    if not cores:
        return []
    k = min(speakers, len(cores))
    labels = np.zeros(len(cores), dtype=int)
    if k > 1:
        labels = cut_tree(linkage(np.stack(vectors), method="average", metric="cosine"),
                          n_clusters=[k]).ravel()
    names = {}
    turns = []
    for (start, stop), label in zip(cores, labels, strict=True):
        names.setdefault(int(label), f"S{len(names) + 1}")
        turns.append(Turn(start, stop, names[int(label)]))
    return merge(turns)


def track_levels(path):
    """Read 20 ms energy frames. A partial last frame uses its actual sample count."""
    levels = []
    with wave.open(str(path), "rb") as stream:
        length = stream.getnframes()
        while raw := stream.readframes(320 * 500):
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
            starts = np.arange(0, len(samples), 320)
            energy = np.add.reduceat(samples ** 2, starts) / np.minimum(320, len(samples) - starts)
            levels.extend(10 * np.log10(np.maximum(energy, 1e-12)))
    return length, np.array(levels)


def channel_turns(paths):
    if len(paths) < 2:
        raise ValueError("Provide at least two synchronized headset tracks")
    activities, levels = [], []
    length = None
    for path in paths:
        regions = speech_regions(path)
        samples, db = track_levels(path)
        if length is not None and length != samples:
            raise ValueError("Headset tracks differ in length")
        length = samples
        centers = np.minimum((np.arange(len(db)) + 0.5) * 0.02, (samples - 0.5) / RATE)
        mask = np.zeros(len(db), dtype=bool)
        for r in regions:
            mask[np.searchsorted(centers, r.start):np.searchsorted(centers, r.end)] = True
        activities.append(mask)
        levels.append(db)
    levels = np.stack(levels)
    active = np.stack(activities) & (levels >= -52) & (levels >= levels.max(axis=0) - 12)
    turns = []
    for i, mask in enumerate(active):
        changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        for lo, hi in changes.reshape(-1, 2):
            turns.append(Turn(lo * 0.02, min(hi * 0.02, length / RATE), f"Mic{i + 1}"))
    return sorted(turns)


def align(words, turns):
    """Retain simultaneous candidates and withhold a primary label on an exact tie."""
    turns = merge(turns)
    out = []
    for word in words:
        left, right = word["start"], word["end"]
        if not 0 <= left < right:
            raise ValueError("Invalid transcript word interval")
        duration = defaultdict(float)
        spans = []
        for t in turns:
            if t.start >= right:
                break
            lo, hi = max(left, t.start), min(right, t.end)
            if hi > lo:
                duration[t.speaker] += hi - lo
                spans.append((lo, hi, t.speaker))
        names = sorted(duration, key=lambda s: (-duration[s], s))
        primary = names[0] if names else None
        if len(names) > 1 and math.isclose(duration[names[0]], duration[names[1]], abs_tol=1e-8):
            primary = None
        overlap = any(a != b and max(lo, start) < min(hi, end)
                      for i, (lo, hi, a) in enumerate(spans) for start, end, b in spans[i+1:])
        out.append({**word, "speaker": primary, "candidates": names, "overlap": overlap})
    return out
