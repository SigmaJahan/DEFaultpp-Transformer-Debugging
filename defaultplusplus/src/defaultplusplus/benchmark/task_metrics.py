"""Per-task metric registry for the kill test.

The sign-flip permutation test ([deform.validation][1]) expects one
scalar per (clean, faulty) seed pair. That scalar is
accuracy for the five GLUE classification tasks (SST-2, QNLI, RTE, MRPC,
QQP) and log-perplexity for the four language-modeling corpora
(LAMBADA, PTB, WikiText-2, OpenWebText).

The registry is the single source of truth for three things:

  1. The HuggingFace Trainer's ``compute_metrics`` callable.
  2. The ``higher_is_better`` flag for the sign-flip test.
  3. The aggregator that reads the scalar from the evaluation output.

[1]: defaultplusplus/deform/validation.py
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np


# ─────────────────────────────────────────────────────────────────────────
# Spec
# ─────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class TaskMetricSpec:
    """How to score one task for the kill test.

    Attributes:
        name:             registered lowercase task id (e.g. ``"sst2"``,
                          ``"wikitext2"``).
        arch:             ``"encoder"`` or ``"decoder"``.
        higher_is_better: passed through to the sign-flip permutation
                          test. Accuracy-style metrics use ``True``.
                          Loss and perplexity metrics use ``False``.
        raw_metrics:      tuple of HF Trainer eval-dict keys the
                          aggregator needs. Members are the un-prefixed
                          names (``"accuracy"``, ``"loss"``). The registry
                          resolves the ``"eval_"`` prefix internally.
        aggregator:       maps a dict containing all ``raw_metrics`` to
                          one scalar. It must be a pure function, since
                          the runner calls it inside the kill-test path.
    """
    name: str
    arch: str
    higher_is_better: bool
    raw_metrics: tuple[str, ...]
    aggregator: Callable[[Mapping[str, float]], float]


def _take(metrics: Mapping[str, float], key: str) -> float:
    """Return ``metrics[key]`` checking both ``key`` and ``eval_<key>``."""
    if key in metrics:
        return float(metrics[key])
    eval_key = f"eval_{key}"
    if eval_key in metrics:
        return float(metrics[eval_key])
    raise KeyError(
        f"task aggregator missing required metric {key!r}; "
        f"available keys: {sorted(metrics)}"
    )


def _accuracy(m: Mapping[str, float]) -> float:
    return _take(m, "accuracy")


def _log_perplexity(m: Mapping[str, float]) -> float:
    """Log-perplexity of a language-modeling evaluation set.

    Log-perplexity is the mean per-token negative log-likelihood. The
    benchmark CLI measures it with cached autoregressive decoding, so KV
    cache faults reach the metric, and reports it as ``eval_loss``.
    """
    return _take(m, "loss")


# ─────────────────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────────────────
TASK_METRICS: dict[str, TaskMetricSpec] = {
    # ── Encoder / GLUE ──────────────────────────────────────────────────
    "sst2": TaskMetricSpec(
        name="sst2", arch="encoder", higher_is_better=True,
        raw_metrics=("accuracy",), aggregator=_accuracy,
    ),
    "qnli": TaskMetricSpec(
        name="qnli", arch="encoder", higher_is_better=True,
        raw_metrics=("accuracy",), aggregator=_accuracy,
    ),
    "rte": TaskMetricSpec(
        name="rte", arch="encoder", higher_is_better=True,
        raw_metrics=("accuracy",), aggregator=_accuracy,
    ),
    "mrpc": TaskMetricSpec(
        name="mrpc", arch="encoder", higher_is_better=True,
        raw_metrics=("accuracy",), aggregator=_accuracy,
    ),
    "qqp": TaskMetricSpec(
        name="qqp", arch="encoder", higher_is_better=True,
        raw_metrics=("accuracy",), aggregator=_accuracy,
    ),

    # ── Decoder / language modeling (log-perplexity = mean eval_loss) ────
    "lambada": TaskMetricSpec(
        name="lambada", arch="decoder", higher_is_better=False,
        raw_metrics=("loss",), aggregator=_log_perplexity,
    ),
    "ptb": TaskMetricSpec(
        name="ptb", arch="decoder", higher_is_better=False,
        raw_metrics=("loss",), aggregator=_log_perplexity,
    ),
    "wikitext2": TaskMetricSpec(
        name="wikitext2", arch="decoder", higher_is_better=False,
        raw_metrics=("loss",), aggregator=_log_perplexity,
    ),
    "openwebtext": TaskMetricSpec(
        name="openwebtext", arch="decoder", higher_is_better=False,
        raw_metrics=("loss",), aggregator=_log_perplexity,
    ),
}


# ─────────────────────────────────────────────────────────────────────────
# Public accessors
# ─────────────────────────────────────────────────────────────────────────
def get_task_spec(task: str) -> TaskMetricSpec:
    """Return the registered spec for ``task`` (case-insensitive).

    Raises:
        KeyError: if the task is not registered. The error message
                  lists the supported task ids so a typo surfaces a
                  useful diagnostic instead of a silent fallback.
    """
    key = task.strip().lower()
    if key not in TASK_METRICS:
        raise KeyError(
            f"Unknown task {task!r}. Supported: {sorted(TASK_METRICS)}. "
            "To add a new task, register a TaskMetricSpec in task_metrics.py."
        )
    return TASK_METRICS[key]


def supported_tasks(arch: str | None = None) -> list[str]:
    """Return registered task ids, optionally filtered by ``arch``."""
    out = sorted(TASK_METRICS)
    if arch is None:
        return out
    arch = arch.lower()
    return [t for t in out if TASK_METRICS[t].arch == arch]


def score_evaluation(task: str, metrics: Mapping[str, float]) -> float:
    """Aggregate a Trainer.evaluate() dict into the one kill-test scalar."""
    spec = get_task_spec(task)
    return float(spec.aggregator(metrics))


# ─────────────────────────────────────────────────────────────────────────
# Trainer compute_metrics builder
# ─────────────────────────────────────────────────────────────────────────
def build_compute_metrics(task: str) -> Callable[[Any], dict[str, float]]:
    """Return a ``compute_metrics`` callable HF Trainer accepts.

    Classification tasks report accuracy from ``(logits, labels)``.
    Language-modeling tasks rely on the evaluation loss the Trainer
    reports by default, so their callable returns nothing.
    """
    spec = get_task_spec(task)
    if "accuracy" not in spec.raw_metrics:
        return _identity_metrics

    def _compute(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        if isinstance(logits, tuple):
            logits = logits[0]
        preds = np.argmax(np.asarray(logits), axis=-1)
        return {"accuracy": float((preds == np.asarray(labels)).mean())}

    return _compute


def _identity_metrics(_eval_pred: Any) -> dict[str, float]:
    return {}


__all__ = [
    "TaskMetricSpec",
    "TASK_METRICS",
    "get_task_spec",
    "supported_tasks",
    "score_evaluation",
    "build_compute_metrics",
]
