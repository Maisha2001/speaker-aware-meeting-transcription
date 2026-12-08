"""Build a portable editor with fictional dialogue and two offline, synthesized voices."""
import argparse
from array import array
import ctypes as ct
from io import BytesIO
import json
from pathlib import Path
import wave
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from espeakng_loader import get_data_path, get_library_path


DIALOGUE = [
    ("Mara", "Let's review the field recorder before Friday's sound check."),
    ("Jules", "The new battery lasted six hours in the cold room. The spare is charging now."),
    ("Mara", "Good. What did the test recording sound like near the river?"),
    ("Jules", "The water came through clearly. We still need a wind cover for the second microphone."),
    ("Mara", "I'll pick one up on Thursday. Let's label both microphone cables before we pack."),
    ("Jules", "I'll print the labels and put the spare memory cards in the side pocket."),
    ("Mara", "Meet at the south entrance at eight. We'll record thirty seconds of room tone first."),
    ("Jules", "Agreed. I'll bring the headphones and check the levels before anyone speaks."),
]
LAUNCHER = '''import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    port = parser.parse_args().port
    handler = partial(SimpleHTTPRequestHandler, directory=str(Path(__file__).resolve().parent))
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/ in your browser. Press Ctrl+C to stop.", flush=True)
        server.serve_forever()
'''


def example():
    lib = ct.CDLL(get_library_path())
    rate = lib.espeak_Initialize(2, 0, str(Path(get_data_path()).parent).encode(), 0)
    if rate <= 0:
        raise RuntimeError("Unable to initialize the offline synthesizer")
    chunk = bytearray()
    callback_type = ct.CFUNCTYPE(ct.c_int, ct.POINTER(ct.c_short), ct.c_int, ct.c_void_p)

    @callback_type
    def receive(samples, count, events):
        if samples and count:
            chunk.extend(ct.string_at(samples, count * 2))
        return 0

    lib.espeak_SetSynthCallback(receive)
    lib.espeak_Synth.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_uint, ct.c_int, ct.c_uint,
                                 ct.c_uint, ct.c_void_p, ct.c_void_p]
    audio = array("h", [0] * 4000)
    segments = []
    try:
        for idx, (speaker, text) in enumerate(DIALOGUE, 1):
            voice = b"en-us+f3" if speaker == "Mara" else b"en+m3"
            if lib.espeak_SetVoiceByName(voice):
                raise RuntimeError("Cannot load the demo voice")
            lib.espeak_SetParameter(1, 155, 0)
            chunk.clear()
            encoded = text.encode("utf-8")
            if lib.espeak_Synth(encoded, len(encoded) + 1, 0, 1, 0, 1, None, None):
                raise RuntimeError("Speech synthesis failed")
            pcm = array("h")
            pcm.frombytes(chunk)
            if not pcm:
                raise ValueError("Empty synthesized line")
            start = len(audio) / 16000
            for j in range(len(pcm) * 16000 // rate):
                left, frac = divmod(j * rate, 16000)
                right = min(left + 1, len(pcm) - 1)
                audio.append(round((pcm[left] * (16000 - frac) + pcm[right] * frac) / 16000))
            segments.append({"id": idx, "speaker": speaker, "start": start, "end": len(audio) / 16000,
                             "text": text, "words": []})
            audio.extend([0] * 7200)
    finally:
        lib.espeak_Terminate()
    buffer = BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(audio.tobytes())
    metadata = {"title": "Field recorder sound check", "description": "Fictional production meeting · English · Two synthesized voices",
                "duration": len(audio) / 16000, "segments": segments}
    return buffer.getvalue(), json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8")


def build(destination):
    folder = Path(__file__).resolve().parents[1] / "src/meeting_transcript/web"
    audio, data = example()
    contents = {f.relative_to(folder).as_posix(): f.read_bytes() for f in folder.rglob("*") if f.is_file()}
    contents["index.html"] = contents["index.html"].replace(b'<html lang="en">', b'<html lang="en" data-mode="demo">')
    contents.update({"sample.wav": audio, "example.json": data, "start_demo.py": LAUNCHER.encode(),
                     "LICENSE": (folder.parents[2] / "LICENSE").read_bytes(),
                     "README.txt": b"Extract this ZIP. Run python start_demo.py and open the printed local address. Python 3.11+ is sufficient. Select a line to seek, correct the text or speaker, then export JSON. Edits stay in this browser and origin. Use the same port between launches to keep browser edits. Pass --port if 8766 is in use. The fictional scripted dialogue was synthesized locally with eSpeak NG. It is a user-interface example, separate from the measured ASR benchmarks.\n"})
    with ZipFile(destination, "x") as out:
        for name, content in sorted(contents.items()):
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            out.writestr(entry, content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)
