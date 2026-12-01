"""Sampled attention probe (``ExtractionConfig.attention_probe``).

With the probe on, the training forward runs with fused attention and no
attention outputs. Attention metrics come from a small no-grad forward
every ``attention_probe_interval`` steps.
"""
from __future__ import annotations

import math

import pytest
import torch

transformers = pytest.importorskip("transformers")

from defaultplusplus import ExtractionConfig, FeatureExtractor  # noqa: E402

pytestmark = pytest.mark.skipif(
    not hasattr(transformers.PreTrainedModel, "set_attn_implementation"),
    reason="switching the attention backend at runtime needs transformers >= 4.48",
)


def _model(name: str):
    t = transformers
    if name == "bert":
        cfg = t.BertConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                           intermediate_size=37, vocab_size=100,
                           max_position_embeddings=64, num_labels=2)
        return t.BertForSequenceClassification(cfg), "encoder"
    cfg = t.LlamaConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2,
                        intermediate_size=37, max_position_embeddings=64)
    return t.LlamaForCausalLM(cfg), "decoder"


def _train(name: str, *, probe: bool, extract: bool = True):
    torch.manual_seed(0)
    model, arch = _model(name)
    model.set_attn_implementation("sdpa")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    gen = torch.Generator().manual_seed(1)
    config = ExtractionConfig(attention_probe=probe, attention_probe_interval=2,
                              attention_probe_batch_size=2,
                              attention_probe_max_seq_len=8)
    fx = FeatureExtractor(model, arch=arch, config=config) if extract else None
    losses = []
    for epoch in range(2):
        for _ in range(4):
            ids = torch.randint(3, 100, (4, 12), generator=gen)
            mask = torch.ones_like(ids)
            labels = ids.clone() if arch == "decoder" else torch.randint(0, 2, (4,), generator=gen)
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            out.loss.backward()
            optimizer.step()
            losses.append(float(out.loss))
            if fx is not None:
                fx.step(loss=out.loss, outputs=out, input_ids=ids, attention_mask=mask,
                        labels=labels, optimizer=optimizer, step_time=0.01)
            optimizer.zero_grad()
        if fx is not None:
            fx.epoch_end(epoch)
    features = fx.finalize() if fx is not None else {}
    return features, losses, model


def _attention_values(features: dict) -> list[float]:
    return [v for k, v in features.items() if k.startswith("attention_entropy__")]


@pytest.mark.parametrize("name", ["bert", "llama"])
def test_probe_fills_attention_metrics_without_attention_outputs(name: str) -> None:
    without_probe, _, _ = _train(name, probe=False)
    with_probe, _, model = _train(name, probe=True)

    # Training never asked for attentions, so only the probe can supply them.
    assert not any(math.isfinite(v) for v in _attention_values(without_probe))
    assert any(math.isfinite(v) and v != 0.0 for v in _attention_values(with_probe))
    # The probe switches to eager attention for its own forward only.
    assert model.config._attn_implementation == "sdpa"


@pytest.mark.parametrize("name", ["bert", "llama"])
def test_probe_does_not_change_the_training_run(name: str) -> None:
    _, plain_losses, _ = _train(name, probe=False, extract=False)
    _, probed_losses, _ = _train(name, probe=True)
    assert probed_losses == pytest.approx(plain_losses)
