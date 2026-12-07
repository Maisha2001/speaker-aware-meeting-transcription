from .corpus import AMI

MODEL = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
REVISION = "f0c48c298fd835726c27956a5d617bad7115627e"
MODEL_FILE = "voxceleb_resnet34_LM.onnx"
MIC_HASHES = {
    "ES2002a": (
        "3bf0627106d6b6f02e5cc8b69f283b70303275c6b354aef3bdc7a50762d3f25e",
        "285ed5b5eaa4f871cc146900d0cf87487ca757aa57a7062def2eb49feaabc23d",
        "f881505606c390b0826a525fec9ecc216e497196adefe7a70fe71522b82e2e92",
        "fa65d53a97074e31bf83da4ab4cc6235f6e7625d6d40bd223158467d7df9f581"),
    "ES2003a": (
        "5a3b066d904bd15f9e8eb7469de8a6f4fe7724d6f746e3011e6e19ab5de2460a",
        "1d8f565db1c441c5c4589f53e70056e1341bdea5d7ef4330e339cb8ff10230d7",
        "953d8da19677ac3bc67f79bd0e6e292f155957f68040e814d07f0070cb8afdc9",
        "ffe0d5dc5162c9d1b461a5ab1880c2507dfb9509a5bc124946ef2337e78a48e1"),
}


def speaker_sources():
    yield MODEL_FILE, f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{MODEL_FILE}", "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068"
    for meeting, digests in MIC_HASHES.items():
        for index, digest in enumerate(digests):
            name = f"{meeting}.Headset-{index}.wav"
            yield name, f"{AMI}AMICorpusMirror/amicorpus/{meeting}/audio/{name}", digest
