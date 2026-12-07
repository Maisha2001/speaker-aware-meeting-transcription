import wave
from dataclasses import dataclass

import numpy as np


RATE = 16_000
CORE_SECONDS = 24


@dataclass(frozen=True)
class Window:
    offset: float
    start: float
    stop: float
    samples: np.ndarray


def windows(path, core_seconds=CORE_SECONDS, context_seconds=3, *, start_window=0):
    """Stream PCM windows with disjoint scoring intervals and shared acoustic context."""
    if core_seconds <= 0 or context_seconds < 0 or core_seconds + 2 * context_seconds > 30:
        raise ValueError("Expected a positive core and a total window of at most 30 seconds")
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected 16 kHz mono, 16-bit PCM WAV")
        total = stream.getnframes()
        core = round(core_seconds * RATE)
        context = round(context_seconds * RATE)
        if not total or not core:
            raise ValueError("Audio and core interval must contain samples")
        if not isinstance(start_window, int) or not 0 <= start_window <= (total + core - 1) // core:
            raise ValueError("Window cursor outside recording")
        for start in range(start_window * core, total, core):
            stop = min(start + core, total)
            left = max(0, start - context)
            right = min(total, stop + context)
            stream.setpos(left)
            raw = stream.readframes(right - left)
            if len(raw) != 2 * (right - left):
                raise ValueError("Truncated PCM payload")
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
            yield Window(left / RATE, start / RATE, stop / RATE, samples)
