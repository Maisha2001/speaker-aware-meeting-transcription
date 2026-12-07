import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

AMI = "https://groups.inf.ed.ac.uk/ami/"
MODEL_ID = "Systran/faster-whisper-tiny"
REVISION = "d90ca5fe260221311c53c58e660288d3deb8d356"
MEETINGS = ("ES2002a", "ES2003a")
ARCHIVE = "ami_public_manual_1.6.2.zip"
AUDIO_HASHES = ("9c76866990fcc8b84006dc32d273ad99df439090b748ebe72103bb78c3216ee7",
                "41cf861afafc20e70061c6cc82b2cb1c620d630be6d13361da928f04fc00beea")
MODEL_HASHES = {
    "config.json": "a73a28cdfe1c43ccc7202fa333d1f89c202477271407ae9a7f19afa52039cac8",
    "vocabulary.txt": "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
    "model.bin": "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1",
    "tokenizer.json": "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
}


def sources():
    yield ARCHIVE, AMI + "AMICorpusAnnotations/" + ARCHIVE, "b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d"
    for meeting, digest in zip(MEETINGS, AUDIO_HASHES, strict=True):
        name = meeting + ".Mix-Headset.wav"
        yield name, f"{AMI}AMICorpusMirror/amicorpus/{meeting}/audio/{name}", digest
    for name, digest in MODEL_HASHES.items():
        yield "whisper-tiny/" + name, f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}", digest


def validate(path, digest):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def prepare(directory, *, download, artifacts=None):
    for name, url, digest in (sources() if artifacts is None else artifacts):
        path = Path(directory) / name
        if path.exists() or not download:
            validate(path, digest)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            temp = Path(out.name)
        try:
            with urlopen(url, timeout=60) as response, temp.open("wb") as out:
                shutil.copyfileobj(response, out)
            validate(temp, digest)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
