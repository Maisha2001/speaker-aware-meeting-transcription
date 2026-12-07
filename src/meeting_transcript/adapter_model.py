import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn.utils import parametrize
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizerFast

from .adaptation_data import CHECKPOINT_REVISION, SEED, training_examples, verify_groups
from .cli import save
from .corpus import ARCHIVE

RANK = 8
ALPHA = 16
EPOCHS = 3
BATCH = 4


class Update(nn.Module):
    def __init__(self, weight):
        super().__init__()
        out_features, in_features = weight.shape
        self.down = nn.Parameter(torch.empty(RANK, in_features))
        self.up = nn.Parameter(torch.zeros(out_features, RANK))
        nn.init.kaiming_uniform_(self.down, a=5 ** 0.5)

    def forward(self, original):
        return original + (ALPHA / RANK) * (self.up @ self.down)


def attach(model):
    model.requires_grad_(False)
    layers = {}
    for i, layer in enumerate(model.model.decoder.layers):
        for name in ("q_proj", "v_proj"):
            linear = getattr(layer.encoder_attn, name)
            parametrize.register_parametrization(linear, "weight", Update(linear.weight))
            layers[f"decoder.{i}.{name}"] = linear
    return layers


def tensors(layers):
    return {f"{key}.{part}": getattr(layer.parametrizations.weight[0], part)
            for key, layer in layers.items() for part in ("up", "down")}


def restore(path, layers):
    params = tensors(layers)
    with safe_open(path, framework="pt") as reader:
        meta = reader.metadata() or {}
        if (meta.get("base_revision"), meta.get("rank"), meta.get("alpha")) != (
                CHECKPOINT_REVISION, str(RANK), str(ALPHA)) or set(reader.keys()) != set(params):
            raise ValueError("Adapter architecture or base revision mismatch")
        with torch.no_grad():
            for key, dest in params.items():
                value = reader.get_tensor(key)
                if value.shape != dest.shape or not torch.isfinite(value).all():
                    raise ValueError(f"Invalid adapter tensor {key}")
                dest.copy_(value)


def train(data, output, device):
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    base = data / "adaptation/whisper"
    groups = verify_groups(data / ARCHIVE)
    model = WhisperForConditionalGeneration.from_pretrained(base, local_files_only=True)
    layers = attach(model)
    model.to(device).train()
    extractor = WhisperFeatureExtractor.from_pretrained(base, local_files_only=True)
    tok = WhisperTokenizerFast.from_pretrained(base, local_files_only=True)
    tok.set_prefix_tokens(language="en", task="transcribe", predict_timestamps=False)
    examples = training_examples(data)
    features = []
    labels = []
    for clip in examples:
        x = extractor(clip.audio, sampling_rate=16000, return_tensors="pt").input_features[0]
        features.append(x)
        labels.append(torch.tensor(tok(clip.reference).input_ids))
    optimizer = torch.optim.AdamW(tensors(layers).values(), lr=3e-4, weight_decay=0.01)
    losses = []
    for epoch in range(1, EPOCHS + 1):
        order = np.random.default_rng(SEED + epoch).permutation(len(labels))
        epoch_loss = []
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]
            ids = nn.utils.rnn.pad_sequence([labels[i] for i in idx], batch_first=True, padding_value=-100)
            decoder = ids[:, :-1].clone().masked_fill(ids[:, :-1] == -100, tok.pad_token_id)
            target = ids[:, 1:].clone()
            target[:, :len(tok.prefix_tokens) - 1] = -100
            pred = model(input_features=torch.stack([features[i] for i in idx]).to(device),
                         decoder_input_ids=decoder.to(device), labels=target.to(device), use_cache=False)
            optimizer.zero_grad(set_to_none=True)
            pred.loss.backward()
            nn.utils.clip_grad_norm_(tensors(layers).values(), 1.0)
            optimizer.step()
            epoch_loss.append(pred.loss.detach().item())
        losses.append(float(np.mean(epoch_loss)))
        path = output / f"epoch-{epoch}.safetensors"
        temp = path.with_suffix(".partial")
        save_file({k: v.detach().cpu().contiguous() for k, v in tensors(layers).items()}, str(temp),
                  metadata={"base_revision": CHECKPOINT_REVISION, "rank": str(RANK), "alpha": str(ALPHA),
                            "epoch": str(epoch)})
        temp.replace(path)
        print(f"Epoch {epoch}: {losses[-1]:.4f}", flush=True)
    result = {"epochs": EPOCHS, "batch_size": BATCH, "seed": SEED, "lr": 3e-4, "rank": RANK,
              "alpha": ALPHA, "trainable_parameters": sum(v.numel() for v in tensors(layers).values()),
              "original_parameters": sum(v.numel() for v in model.parameters() if not v.requires_grad),
              "examples": len(labels), "sampled_audio_seconds": sum(len(c.audio) / 16000 for c in examples),
              "optimizer_steps": EPOCHS * len(range(0, len(labels), BATCH)), "mean_batch_loss": losses,
              "device": str(device), "participant_split": groups, "wall_seconds": perf_counter() - started,
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else 0}
    save(output / "training.json", result)


def export(data, output, adapter=None):
    from tempfile import TemporaryDirectory
    from ctranslate2.converters import TransformersConverter

    if output.exists():
        raise FileExistsError(output)
    source = data / "adaptation/whisper"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp)
        base = source
        if adapter is not None:
            model = WhisperForConditionalGeneration.from_pretrained(source, local_files_only=True)
            layers = attach(model)
            restore(adapter, layers)
            for layer in layers.values():
                parametrize.remove_parametrizations(layer, "weight", leave_parametrized=True)
            base = stage / "merged"
            model.save_pretrained(base)
            WhisperTokenizerFast.from_pretrained(source).save_pretrained(base)
            WhisperFeatureExtractor.from_pretrained(source).save_pretrained(base)
        converter = TransformersConverter(str(base), copy_files=["tokenizer.json", "preprocessor_config.json"])
        staged = stage / "ct2"
        converter.convert(str(staged), quantization="float32")
        for name in ("tokenizer.json", "preprocessor_config.json"):
            shutil.copyfile(source / name, staged / name)
        staged.replace(output)
