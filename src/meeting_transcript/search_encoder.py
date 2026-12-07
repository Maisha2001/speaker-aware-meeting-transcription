from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .corpus import sources
from .speaker_data import MODEL_FILE, speaker_sources

REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
QUANTIZED = "model_quint8_avx2.onnx"


def service_assets():
    yield from (entry for entry in sources() if entry[0].startswith("whisper-tiny/"))
    yield next(entry for entry in speaker_sources() if entry[0] == MODEL_FILE)
    prefix = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
    yield "search/tokenizer.json", prefix + "tokenizer.json", "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8"
    yield "search/" + QUANTIZED, prefix + "onnx/" + QUANTIZED, "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f"


class SearchEncoder:
    def __init__(self, folder):
        folder = Path(folder)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.model = ort.InferenceSession(str(folder / QUANTIZED), sess_options=options,
                                          providers=["CPUExecutionProvider"])

    def __call__(self, texts):
        if not texts:
            return []
        tokens = self.tokenizer.encode_batch(texts)
        inputs = {key: np.asarray([getattr(t, attr) for t in tokens], dtype=np.int64)
                  for key, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                    ("token_type_ids", "type_ids"))}
        hidden = self.model.run(None, inputs)[0]
        mask = inputs["attention_mask"][:, :, None]
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
        return (pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)).astype(np.float32)
