from time import perf_counter

from .audio import RATE, windows


def decode_window(window, model, language):
    segments, _ = model.transcribe(
        window.samples, language=language, beam_size=1, temperature=0.0,
        word_timestamps=True, condition_on_previous_text=False, vad_filter=True,
    )
    right = window.offset + len(window.samples) / RATE
    for segment in segments:
        for word in segment.words or ():
            start = max(window.offset, window.offset + word.start)
            end = min(right, window.offset + word.end)
            if end <= start or not word.word.strip():
                continue
            if window.start <= (start + end) / 2 < window.stop:
                yield {"start": round(start, 4), "end": round(end, 4),
                       "text": word.word.strip(), "probability": float(word.probability)}


def transcribe(path, model, language="en"):
    started = perf_counter()
    words = []
    count = 0
    first_word = None
    for window in windows(path):
        count += 1
        for word in decode_window(window, model, language):
            if first_word is None:
                first_word = perf_counter() - started
            words.append(word)
        duration = window.stop
    elapsed = perf_counter() - started
    return {"duration_seconds": duration, "window_count": count, "words": words,
            "runtime_seconds": elapsed, "real_time_factor": elapsed / duration,
            "first_word_seconds": first_word, "language": language}
