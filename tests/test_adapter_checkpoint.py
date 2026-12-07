import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from safetensors.torch import save_file
from transformers import WhisperConfig, WhisperForConditionalGeneration
from meeting_transcript.adapter_model import ALPHA, CHECKPOINT_REVISION, RANK, attach, restore, tensors


def tiny():
    config = WhisperConfig(vocab_size=32, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                           decoder_start_token_id=1, d_model=16, encoder_layers=1, decoder_layers=1,
                           encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
                           decoder_ffn_dim=32, max_source_positions=4, max_target_positions=12)
    return WhisperForConditionalGeneration(config)


def test_trainable_path_reload_and_merge(tmp_path):
    model = tiny()
    original = model.model.decoder.layers[0].encoder_attn.q_proj.weight.detach().clone()
    layers = attach(model)
    linear = layers["decoder.0.q_proj"]
    assert torch.equal(linear.weight, original)
    x = torch.randn(3, 16)
    linear(x).square().sum().backward()
    params = tensors(layers)
    assert params["decoder.0.q_proj.up"].grad.abs().sum() > 0
    assert not linear.parametrizations.weight.original.requires_grad
    with torch.no_grad():
        params["decoder.0.q_proj.up"].fill_(0.1)
    adapted = linear.weight.detach().clone()
    path = tmp_path / "adapter.safetensors"
    save_file({k: v.detach() for k, v in params.items()}, str(path),
              metadata={"base_revision": CHECKPOINT_REVISION, "alpha": str(ALPHA), "rank": str(RANK)})
    with torch.no_grad():
        params["decoder.0.q_proj.up"].zero_()
    restore(path, layers)
    torch.nn.utils.parametrize.remove_parametrizations(linear, "weight", leave_parametrized=True)
    assert torch.allclose(adapted, linear.weight) and not torch.equal(adapted, original)


def test_wrong_checkpoint_rejected(tmp_path):
    path = tmp_path / "wrong.safetensors"
    save_file({"wrong": torch.zeros(1)}, str(path))
    with pytest.raises(ValueError, match="mismatch"):
        restore(path, attach(tiny()))
