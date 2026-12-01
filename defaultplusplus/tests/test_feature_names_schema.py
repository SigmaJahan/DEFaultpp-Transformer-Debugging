"""The ``feature_names`` schema is the feature column list.

The schema must be available before any step, depend only on the
architecture family, and equal the keys that ``finalize()`` returns.
"""
from __future__ import annotations

import pytest
import torch


def _build_tiny_distilbert():
    pytest.importorskip("transformers")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = "hf-internal-testing/tiny-random-DistilBertForSequenceClassification"
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or "[PAD]"
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=2, output_attentions=True)
    return model, tok


def _train_n_epochs(fx, model, optim, enc, n: int, val_dict: dict) -> None:
    for ep in range(n):
        out = model(**enc)
        out.loss.backward()
        optim.step()
        fx.step(
            loss=out.loss, outputs=out,
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            labels=enc["labels"],
            optimizer=optim, step_time=0.01,
        )
        optim.zero_grad()
        fx.epoch_end(ep)
        fx.record_validation(ep, val_dict)


def _encoded(tok):
    enc = tok(["ok", "bad", "good"] * 4, padding=True, truncation=True,
              return_tensors="pt", max_length=8)
    enc["labels"] = torch.tensor([1, 0, 1] * 4)
    return enc


def test_feature_names_available_before_any_collect_step() -> None:
    model, _ = _build_tiny_distilbert()
    from defaultplusplus import FeatureExtractor
    from defaultplusplus.extraction.feature_schema import schema_columns

    fx = FeatureExtractor(model, arch="encoder")
    assert fx.feature_names == schema_columns("encoder")
    assert len(fx.feature_names) == 1600


@pytest.mark.parametrize("n_epochs", [3, 7])
def test_finalize_keys_equal_feature_names(n_epochs: int) -> None:
    """Runs of different length return the same columns, in schema order."""
    model, tok = _build_tiny_distilbert()
    enc = _encoded(tok)
    from defaultplusplus import FeatureExtractor
    from torch.optim import AdamW

    model.train()
    optim = AdamW(model.parameters(), lr=1e-4)
    with FeatureExtractor(model, arch="encoder") as fx:
        expected = list(fx.feature_names)
        _train_n_epochs(fx, model, optim, enc, n_epochs,
                        {"accuracy": 0.85, "ece": 0.1})
        features = fx.finalize()
    assert list(features) == expected


def test_unrecorded_validation_metric_is_missing() -> None:
    """A metric the run never measured is NaN, never a substitute value."""
    model, tok = _build_tiny_distilbert()
    enc = _encoded(tok)
    from defaultplusplus import FeatureExtractor
    from torch.optim import AdamW

    model.train()
    optim = AdamW(model.parameters(), lr=1e-4)
    with FeatureExtractor(model, arch="encoder") as fx:
        _train_n_epochs(fx, model, optim, enc, 3, {"accuracy": 0.85})
        features = fx.finalize()
    assert features["validation_primary_metric__phase_final_value"] == pytest.approx(0.85)
    for key in (k for k in features if k.startswith("validation_ece__")):
        assert features[key] != features[key]


def test_validate_feature_names_passes_on_matching_schema() -> None:
    model, _ = _build_tiny_distilbert()
    from defaultplusplus import FeatureExtractor

    fx = FeatureExtractor(model, arch="encoder")
    fx.collector.validate_feature_names(list(fx.feature_names))


def test_validate_feature_names_raises_with_diff_summary() -> None:
    model, _ = _build_tiny_distilbert()
    from defaultplusplus import FeatureExtractor

    fx = FeatureExtractor(model, arch="encoder")
    expected = list(fx.feature_names) + ["my_made_up_column"]
    dropped = "train_loss__epoch_mean__phase_final_value"
    expected.remove(dropped)
    with pytest.raises(ValueError) as excinfo:
        fx.collector.validate_feature_names(expected)
    msg = str(excinfo.value)
    assert "my_made_up_column" in msg
    assert dropped in msg


def test_encoder_schema_omits_decoder_only_keys() -> None:
    model, _ = _build_tiny_distilbert()
    from defaultplusplus import FeatureExtractor

    names = set(FeatureExtractor(model, arch="encoder").feature_names)
    assert not any(k.startswith(("cache_", "attention_mass_future__")) for k in names)


def test_decoder_schema_includes_decoder_only_keys() -> None:
    pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM
    from defaultplusplus import FeatureExtractor

    model = AutoModelForCausalLM.from_pretrained(
        "hf-internal-testing/tiny-random-GPT2LMHeadModel")
    names = FeatureExtractor(model, arch="decoder").feature_names
    assert len(names) == 1705
    assert "cache_kl_divergence__epoch_mean__phase_final_value" in names
    assert "cache_hidden_similarity__epoch_burst__phase_slope" in names
    assert ("attention_mass_future__final_layer_value__epoch_std__phase_early_mean"
            in names)
