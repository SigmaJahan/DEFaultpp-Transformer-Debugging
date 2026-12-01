"""Tests for the per-task metric registry (kill-test scoring)."""
from __future__ import annotations

import math

import numpy as np
import pytest


# ─────────────────────────────────────────────────────────────────────────
# Registry coverage
# ─────────────────────────────────────────────────────────────────────────
def test_registry_holds_exactly_the_benchmark_tasks() -> None:
    from defaultplusplus.benchmark.task_metrics import TASK_METRICS

    expected = {
        # GLUE
        "sst2", "qnli", "rte", "mrpc", "qqp",
        # Decoder LM
        "lambada", "ptb", "wikitext2", "openwebtext",
    }
    assert set(TASK_METRICS) == expected


def test_supported_tasks_filters_by_arch() -> None:
    from defaultplusplus.benchmark.task_metrics import supported_tasks

    encoders = set(supported_tasks("encoder"))
    decoders = set(supported_tasks("decoder"))
    assert "sst2" in encoders and "wikitext2" in decoders
    assert encoders.isdisjoint(decoders)


def test_get_task_spec_is_case_insensitive() -> None:
    from defaultplusplus.benchmark.task_metrics import get_task_spec

    a = get_task_spec("SST2")
    b = get_task_spec("sst2")
    assert a is b


def test_unknown_task_raises_with_helpful_message() -> None:
    from defaultplusplus.benchmark.task_metrics import get_task_spec

    with pytest.raises(KeyError, match="Unknown task"):
        get_task_spec("imagenet")


# ─────────────────────────────────────────────────────────────────────────
# higher_is_better aligns with the kill-test direction
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("task,direction", [
    ("sst2", True), ("qnli", True), ("rte", True),
    ("mrpc", True), ("qqp", True),
    ("lambada", False), ("ptb", False), ("wikitext2", False), ("openwebtext", False),
])
def test_higher_is_better_per_task(task: str, direction: bool) -> None:
    from defaultplusplus.benchmark.task_metrics import get_task_spec

    spec = get_task_spec(task)
    assert spec.higher_is_better is direction, (
        f"{task} should set higher_is_better={direction}; got {spec.higher_is_better}"
    )


# ─────────────────────────────────────────────────────────────────────────
# Aggregator correctness
# ─────────────────────────────────────────────────────────────────────────
def test_sst2_aggregator_returns_accuracy_directly() -> None:
    from defaultplusplus.benchmark.task_metrics import score_evaluation

    score = score_evaluation("sst2", {"eval_accuracy": 0.83, "eval_loss": 0.40})
    assert score == pytest.approx(0.83)


@pytest.mark.parametrize("task", ["mrpc", "qqp"])
def test_mrpc_and_qqp_score_accuracy(task: str) -> None:
    """Accuracy is the metric for every GLUE task."""
    from defaultplusplus.benchmark.task_metrics import score_evaluation

    score = score_evaluation(task, {"eval_accuracy": 0.80, "eval_f1": 0.60})
    assert score == pytest.approx(0.80)


def test_wikitext_aggregator_uses_eval_loss() -> None:
    from defaultplusplus.benchmark.task_metrics import score_evaluation

    score = score_evaluation("wikitext2", {"eval_loss": 2.78})
    assert score == pytest.approx(2.78)


def test_aggregator_raises_when_required_metric_missing() -> None:
    """The kill-test fails closed if HF returned an unexpected eval shape."""
    from defaultplusplus.benchmark.task_metrics import score_evaluation

    with pytest.raises(KeyError, match="missing required metric"):
        score_evaluation("mrpc", {"eval_f1": 0.80})


def test_aggregator_accepts_unprefixed_keys() -> None:
    """``score_evaluation`` works whether HF returned ``accuracy`` or ``eval_accuracy``."""
    from defaultplusplus.benchmark.task_metrics import score_evaluation

    score = score_evaluation("sst2", {"accuracy": 0.77})
    assert score == pytest.approx(0.77)


# ─────────────────────────────────────────────────────────────────────────
# build_compute_metrics
# ─────────────────────────────────────────────────────────────────────────
def test_compute_metrics_for_sst2_emits_accuracy() -> None:
    from defaultplusplus.benchmark.task_metrics import build_compute_metrics

    fn = build_compute_metrics("sst2")
    logits = np.array([[0.1, 0.9], [0.7, 0.3], [0.2, 0.8]])
    labels = np.array([1, 0, 1])
    out = fn((logits, labels))
    assert out == {"accuracy": 1.0}


def test_compute_metrics_for_mrpc_emits_accuracy_only() -> None:
    from defaultplusplus.benchmark.task_metrics import build_compute_metrics

    fn = build_compute_metrics("mrpc")
    logits = np.array([[-1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, -1.0]])
    labels = np.array([1, 0, 1, 0])
    assert fn((logits, labels)) == {"accuracy": pytest.approx(0.5)}


def test_compute_metrics_for_wikitext_returns_empty() -> None:
    """Decoder LM reports log-perplexity as eval_loss, so compute_metrics
    returns nothing."""
    from defaultplusplus.benchmark.task_metrics import build_compute_metrics

    fn = build_compute_metrics("wikitext2")
    out = fn((np.zeros((4, 8, 100)), np.zeros((4, 8))))
    assert out == {}


# ─────────────────────────────────────────────────────────────────────────
# CLI _validate_tasks
# ─────────────────────────────────────────────────────────────────────────
def test_validate_tasks_rejects_unknown_task() -> None:
    from defaultplusplus.benchmark.cli import _validate_tasks

    with pytest.raises(SystemExit, match="Unknown task"):
        _validate_tasks(("imagenet",), arch="encoder")


def test_validate_tasks_rejects_arch_mismatch() -> None:
    from defaultplusplus.benchmark.cli import _validate_tasks

    with pytest.raises(SystemExit, match="incompatible"):
        _validate_tasks(("wikitext2",), arch="encoder")


def test_validate_tasks_passes_for_supported_combo() -> None:
    from defaultplusplus.benchmark.cli import _validate_tasks

    # Should not raise.
    _validate_tasks(("sst2", "mrpc"), arch="encoder")
    _validate_tasks(("wikitext2",), arch="decoder")


def test_validate_tasks_rejects_empty_tasks() -> None:
    from defaultplusplus.benchmark.cli import _validate_tasks

    with pytest.raises(SystemExit, match="at least one"):
        _validate_tasks((), arch="encoder")


@pytest.mark.parametrize("task", ["mnli", "stsb", "cola", "wikitext"])
def test_tasks_outside_the_benchmark_tasks_are_rejected(task: str) -> None:
    from defaultplusplus.benchmark.task_metrics import get_task_spec

    with pytest.raises(KeyError):
        get_task_spec(task)
