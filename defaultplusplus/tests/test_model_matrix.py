"""Extraction runs on every supported architecture family.

The models are built from small configs, so the test needs no network
access. The matrix covers the layouts that differ inside a layer:

  - BERT, RoBERTa and ELECTRA split the FFN into ``intermediate`` and
    ``output.dense``, so the FFN input and output only share a width
    when the output is read after ``output.dense``.
  - DistilBERT keeps the FFN in one ``ffn`` module.
  - GPT-2 fuses Q, K and V into one ``c_attn`` matrix.
  - Llama, Mistral and Qwen2 use grouped-query attention, so K and V
    have fewer heads than Q. Qwen2 adds a bias to the Q, K and V
    projections.
  - GPT-Neo keeps separate Q, K and V projections and alternates global
    and local attention layers.
"""
from __future__ import annotations

import math

import pytest
import torch

transformers = pytest.importorskip("transformers")

from defaultplusplus import FeatureExtractor  # noqa: E402

_SMALL = dict(
    hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
    intermediate_size=37, vocab_size=100, max_position_embeddings=64,
)


def _build(name: str):
    t = transformers
    if name == "bert":
        return t.BertForSequenceClassification(t.BertConfig(**_SMALL, num_labels=2)), "encoder"
    if name == "roberta":
        cfg = t.RobertaConfig(**_SMALL, num_labels=2, pad_token_id=1)
        return t.RobertaForSequenceClassification(cfg), "encoder"
    if name == "electra":
        cfg = t.ElectraConfig(**_SMALL, embedding_size=32, num_labels=2)
        return t.ElectraForSequenceClassification(cfg), "encoder"
    if name == "distilbert":
        cfg = t.DistilBertConfig(
            vocab_size=100, dim=32, n_layers=2, n_heads=4, hidden_dim=37,
            max_position_embeddings=64, num_labels=2,
        )
        return t.DistilBertForSequenceClassification(cfg), "encoder"
    if name == "gpt2":
        cfg = t.GPT2Config(vocab_size=100, n_embd=32, n_layer=2, n_head=4, n_positions=64)
        return t.GPT2LMHeadModel(cfg), "decoder"
    if name == "llama":
        cfg = t.LlamaConfig(
            vocab_size=100, hidden_size=32, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2,
            intermediate_size=37, max_position_embeddings=64,
        )
        return t.LlamaForCausalLM(cfg), "decoder"
    if name == "mistral":
        cfg = t.MistralConfig(
            vocab_size=100, hidden_size=32, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2,
            intermediate_size=37, max_position_embeddings=64,
        )
        return t.MistralForCausalLM(cfg), "decoder"
    if name == "qwen2":
        cfg = t.Qwen2Config(
            vocab_size=100, hidden_size=32, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2,
            intermediate_size=37, max_position_embeddings=64,
        )
        return t.Qwen2ForCausalLM(cfg), "decoder"
    if name == "gpt_neo":
        cfg = t.GPTNeoConfig(
            vocab_size=100, hidden_size=32, num_layers=2, num_heads=4,
            attention_types=[[["global", "local"], 1]], window_size=8,
            intermediate_size=37, max_position_embeddings=64,
        )
        return t.GPTNeoForCausalLM(cfg), "decoder"
    raise KeyError(name)


@pytest.mark.parametrize(
    "name", ["bert", "roberta", "electra", "distilbert", "gpt2", "llama",
             "mistral", "qwen2", "gpt_neo"],
)
def test_extraction_runs_on_architecture(name: str) -> None:
    torch.manual_seed(0)
    model, arch = _build(name)
    model.config._attn_implementation = "eager"
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    gen = torch.Generator().manual_seed(1)

    with FeatureExtractor(model, arch=arch) as fx:
        for epoch in range(2):
            for _ in range(2):
                ids = torch.randint(3, 100, (4, 10), generator=gen)
                mask = torch.ones_like(ids)
                labels = (ids.clone() if arch == "decoder"
                          else torch.randint(0, 2, (4,), generator=gen))
                out = model(input_ids=ids, attention_mask=mask, labels=labels,
                            output_attentions=True, output_hidden_states=True)
                out.loss.backward()
                optimizer.step()
                fx.step(loss=out.loss, outputs=out, input_ids=ids,
                        attention_mask=mask, labels=labels, optimizer=optimizer,
                        step_time=0.01)
                optimizer.zero_grad()
            fx.epoch_end(epoch)
            with torch.no_grad():
                val = model(input_ids=ids, attention_mask=mask)
            fx.update_validation_calibration(val.logits, labels, attention_mask=mask)
            fx.record_validation(epoch, {"accuracy": 0.5, "loss": 0.7})
        features = fx.finalize()

    assert len(features) == (1600 if arch == "encoder" else 1705)
    # Gradient norm volatility needs more steps than this short run has.
    missing = {k for k, v in features.items()
               if isinstance(v, float) and math.isnan(v)
               and not k.startswith("grad_norm_volatility")}
    assert not missing, sorted(missing)[:10]
    # The FFN and Q/K metrics depend on the layer layout of each family.
    assert any(k.startswith("ffn_out_norm") for k in features)
    assert any(k.startswith("pre_softmax_score_mean") for k in features)
