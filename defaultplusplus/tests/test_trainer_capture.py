"""``DEFaultPlusTrainer`` hands batches and outputs to the callback.

A plain ``transformers.Trainer`` passes neither the batch nor the model
outputs to callbacks, so attention metrics are missing. The trainer
subclass shipped in ``hf_callback`` forwards both.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("accelerate", reason="accelerate is required by HF Trainer")

from defaultplusplus.hf_callback import DEFaultPlusCallback  # noqa: E402


class _Batches(torch.utils.data.Dataset):
    def __init__(self) -> None:
        gen = torch.Generator().manual_seed(0)
        self.ids = torch.randint(3, 100, (16, 10), generator=gen)
        self.labels = torch.randint(0, 2, (16,), generator=gen)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i],
                "attention_mask": torch.ones_like(self.ids[i]),
                "labels": self.labels[i]}


def _train(trainer_cls, tmp_path: Path) -> dict:
    torch.manual_seed(0)
    cfg = transformers.DistilBertConfig(
        vocab_size=100, dim=32, n_layers=2, n_heads=4, hidden_dim=37,
        max_position_embeddings=64, num_labels=2,
    )
    # Keep the attention implementation the library picks (``sdpa`` on
    # transformers 5.x). The extractor must switch it to eager itself.
    model = transformers.DistilBertForSequenceClassification(cfg)
    callback = DEFaultPlusCallback(arch="encoder")
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path / trainer_cls.__name__), num_train_epochs=2,
        per_device_train_batch_size=4, save_strategy="no", report_to=[],
        use_cpu=True,
    )
    trainer_cls(model=model, args=args, train_dataset=_Batches(),
                callbacks=[callback]).train()
    assert callback.feature_vector
    return callback.feature_vector


def _attention_values(features: dict) -> list[float]:
    return [v for k, v in features.items() if k.startswith("attention_entropy__")]


def test_defaultplus_trainer_records_attention_metrics(tmp_path: Path) -> None:
    from defaultplusplus.hf_callback import DEFaultPlusTrainer

    with_capture = _attention_values(_train(DEFaultPlusTrainer, tmp_path))
    without_capture = _attention_values(_train(transformers.Trainer, tmp_path))

    assert any(math.isfinite(v) and v != 0.0 for v in with_capture)
    assert not any(math.isfinite(v) for v in without_capture)


def test_defaultplus_trainer_is_exported() -> None:
    import defaultplusplus
    from defaultplusplus.hf_callback import DEFaultPlusTrainer

    assert defaultplusplus.DEFaultPlusTrainer is DEFaultPlusTrainer
    assert issubclass(DEFaultPlusTrainer, transformers.Trainer)


def test_defaultplus_trainer_records_gradients_and_validation_ece(tmp_path: Path) -> None:
    from defaultplusplus.hf_callback import DEFaultPlusTrainer

    torch.manual_seed(0)
    cfg = transformers.DistilBertConfig(
        vocab_size=100, dim=32, n_layers=2, n_heads=4, hidden_dim=37,
        max_position_embeddings=64, num_labels=2,
    )
    model = transformers.DistilBertForSequenceClassification(cfg)
    callback = DEFaultPlusCallback(arch="encoder")
    params = transformers.TrainingArguments.__init__.__code__.co_varnames
    eval_key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    args = transformers.TrainingArguments(
        output_dir=str(tmp_path / "eval"), num_train_epochs=3,
        per_device_train_batch_size=4, per_device_eval_batch_size=4,
        save_strategy="no", report_to=[], use_cpu=True, **{eval_key: "epoch"},
    )
    DEFaultPlusTrainer(model=model, args=args, train_dataset=_Batches(),
                       eval_dataset=_Batches(), callbacks=[callback]).train()
    features = callback.feature_vector
    assert math.isfinite(features["grad_norm_total__epoch_mean__phase_final_mean"])
    assert math.isfinite(features["grad_norm_attn__epoch_mean__phase_final_mean"])
    assert 0.0 <= features["validation_ece__phase_final_value"] <= 1.0
