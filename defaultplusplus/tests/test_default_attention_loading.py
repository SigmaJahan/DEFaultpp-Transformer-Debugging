"""Attention metrics on models loaded the default way.

transformers 5.x loads models with ``attn_implementation="sdpa"``, which
returns no attention weights. ``FeatureExtractor`` must switch such a
model to eager attention in full-capture mode, so the README quick-start
loop yields measured attention features without any manual setup.
"""
from __future__ import annotations

import logging
import math

import pytest
import torch

transformers = pytest.importorskip("transformers")

from defaultplusplus import ExtractionConfig, FeatureExtractor  # noqa: E402

_TINY_BERT = "hf-internal-testing/tiny-random-BertForSequenceClassification"


def _load_default():
    try:
        return transformers.AutoModelForSequenceClassification.from_pretrained(
            _TINY_BERT, num_labels=2)
    except Exception as exc:  # pragma: no cover - offline machines
        pytest.skip(f"could not load {_TINY_BERT}: {exc}")


def _run(model, config=None) -> dict:
    torch.manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    vocab = model.config.vocab_size
    with FeatureExtractor(model, arch="encoder", config=config) as fx:
        for epoch in range(2):
            for _ in range(3):
                ids = torch.randint(5, vocab, (4, 12))
                mask = torch.ones_like(ids)
                labels = torch.randint(0, 2, (4,))
                kwargs = {}
                if config is None or not config.attention_probe:
                    kwargs = {"output_attentions": True}
                out = model(input_ids=ids, attention_mask=mask, labels=labels,
                            output_hidden_states=True, **kwargs)
                out.loss.backward()
                opt.step()
                fx.step(loss=out.loss, outputs=out, input_ids=ids,
                        attention_mask=mask, labels=labels, optimizer=opt)
                opt.zero_grad()
            fx.epoch_end(epoch)
            fx.record_validation(epoch, {"accuracy": 0.5, "loss": 1.0})
    return fx.feature_vector


def _nonzero_attention(features: dict) -> int:
    return sum(1 for k, v in features.items()
               if k.startswith("attention_entropy__") and math.isfinite(v) and v != 0.0)


def test_default_loaded_model_gets_attention_features(caplog) -> None:
    model = _load_default()
    before = model.config._attn_implementation
    with caplog.at_level(logging.WARNING, logger="defaultplusplus.api"):
        features = _run(model)
    assert _nonzero_attention(features) > 0
    assert model.config._attn_implementation == "eager"
    if before != "eager":
        assert any("switched the model" in r.message for r in caplog.records)


def test_opt_out_keeps_sdpa_and_warns(caplog) -> None:
    model = _load_default()
    if not hasattr(model, "set_attn_implementation"):
        pytest.skip("needs transformers with set_attn_implementation")
    model.set_attn_implementation("sdpa")
    config = ExtractionConfig(force_eager_attention=False)
    with caplog.at_level(logging.WARNING, logger="defaultplusplus.api"):
        features = _run(model, config)
    assert model.config._attn_implementation == "sdpa"
    assert _nonzero_attention(features) == 0
    messages = " ".join(r.message for r in caplog.records)
    assert "carry no attention weights" in messages
    assert "attention-entropy features are missing" in messages
