"""The fixed-length feature schema and the per-step recorder that fills it.

Column names follow the layer, epoch and phase aggregation grid::

    {metric}__{layer_summary}__{epoch_stat}__{phase_stat}   layer-internal
    {metric}__{epoch_stat}__{phase_stat}                    gradient, behavioral
    {metric}__{phase_stat}                                  validation

The metric modules emit layer-internal measurements as ``L{i}_{metric}``
and step-level measurements as ``{metric}``, using the metric names
below. :class:`StepRecorder` keeps one row of these measurements
per training step (NaN where a value was not measured) and turns them
into a :class:`TrainingTrace`. :func:`build_feature_vector` then
aggregates layer, then epoch, then training phase.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from .feature_construction import (
    EPOCH_STATS,
    LAYER_SUMMARIES,
    PHASE_STATS,
    EpochTrace,
    LayerInternalTrace,
    StepTrace,
    TrainingTrace,
    build_feature_vector,
)

# Layer-internal metric types (C_int).
LAYER_INTERNAL_COMMON = (
    "attention_entropy", "attention_mass_pad", "head_similarity_mean",
    "attention_head_util", "attention_weight_eff_rank",
    "attention_cross_example_leak", "pre_softmax_score_mean", "ffn_out_norm",
    "ln_gamma_norm", "ln_post_std", "res_cos_sim", "cka_layer_sim",
    "qkv_alignment_qk_cos_mean", "qkv_alignment_qv_cos_mean",
    "qkv_alignment_kv_cos_mean",
)
LAYER_INTERNAL_DECODER_EXTRA = ("attention_mass_future",)

# Gradient metric types (C_opt): 5 components x 3 kinds + 6 global.
GRAD_COMPONENTS = ("attn", "ffn", "layernorm", "qkv", "emb")
GRAD_KINDS = ("grad_norm", "update_ratio", "update_active")
GLOBAL_GRAD = ("grad_norm_total", "grad_noise_scale", "gradient_variance",
               "grad_zero_ratio", "gradient_vanish", "gradient_explode")

# Behavioral metric types (C_train).
BEHAVIORAL_COMMON = (
    "embedding_norm_mean", "embedding_token_var", "positional_sensitivity",
    "train_loss", "grad_norm_volatility", "runtime_step_time",
    "runtime_peak_mem", "logit_confidence_mean", "logit_entropy",
    "logit_margin_mean",
)
BEHAVIORAL_DECODER_EXTRA = ("cache_hidden_similarity", "cache_kl_divergence")

# Validation metric types (C_eval).
VALIDATION = ("validation_primary_metric", "validation_ece")


def _check_arch(arch: str) -> None:
    if arch not in ("encoder", "decoder"):
        raise ValueError(f"arch must be 'encoder' or 'decoder'; got {arch!r}")


def layer_metrics(arch: str) -> list[str]:
    """Return the layer-internal metric types for ``arch``."""
    _check_arch(arch)
    extra = LAYER_INTERNAL_DECODER_EXTRA if arch == "decoder" else ()
    return list(LAYER_INTERNAL_COMMON) + list(extra)


def step_metrics(arch: str) -> list[str]:
    """Return the gradient and behavioral metric types for ``arch``."""
    _check_arch(arch)
    grad = [f"{k}_{c}" for c in GRAD_COMPONENTS for k in GRAD_KINDS] + list(GLOBAL_GRAD)
    extra = BEHAVIORAL_DECODER_EXTRA if arch == "decoder" else ()
    return grad + list(BEHAVIORAL_COMMON) + list(extra)


def schema_columns(arch: str) -> list[str]:
    """Return the ordered feature column list for ``arch``."""
    cols = [f"{b}__{ls}__{es}__{ps}" for b in layer_metrics(arch)
            for ls in LAYER_SUMMARIES for es in EPOCH_STATS for ps in PHASE_STATS]
    cols += [f"{b}__{es}__{ps}" for b in step_metrics(arch)
             for es in EPOCH_STATS for ps in PHASE_STATS]
    cols += [f"{b}__{ps}" for b in VALIDATION for ps in PHASE_STATS]
    return cols


def _series(history: Mapping[str, Sequence], key: str) -> list[float] | None:
    pairs = history.get(key)
    if not pairs:
        return None
    out = []
    for _, value in pairs:
        try:
            out.append(float(value))
        except (TypeError, ValueError):
            out.append(math.nan)
    return out


def validation_series(history: Mapping[str, Sequence], arch: str) -> dict[str, list[float]]:
    """Return the validation metric sequences, one value per validation checkpoint.

    ``history`` maps ``val_*`` keys to ``(epoch, value)`` pairs in the
    order they were recorded.

    validation_primary_metric
        Encoders use ``val_primary_metric`` when the caller records the
        task's primary metric and otherwise ``val_accuracy``. Decoders use
        perplexity, from ``val_perplexity`` or as ``exp(val_loss)``,
        stored as ``log1p(perplexity)`` with perplexity clipped to
        [0, 1e12], the scale of the DEFault-bench columns.
    validation_ece
        ``val_ece``, the expected calibration error of the validation pass.
    """
    _check_arch(arch)
    out: dict[str, list[float]] = {}
    if arch == "encoder":
        primary = _series(history, "val_primary_metric") or _series(history, "val_accuracy")
    else:
        primary = _series(history, "val_perplexity")
        if primary is None:
            loss = _series(history, "val_loss")
            if loss is not None:
                primary = [math.exp(min(v, 700.0)) if math.isfinite(v) else math.nan
                           for v in loss]
        if primary is not None:
            primary = [math.log1p(min(max(v, 0.0), 1e12)) if math.isfinite(v) else math.nan
                       for v in primary]
    if primary is not None:
        out["validation_primary_metric"] = primary
    ece = _series(history, "val_ece")
    if ece is not None:
        out["validation_ece"] = ece
    return out


class StepRecorder:
    """Per-step measurement rows for the feature-schema metrics of one run."""

    def __init__(self, arch: str, num_layers: int) -> None:
        self.arch = arch
        self.num_layers = int(num_layers)
        self.layer_names = layer_metrics(arch)
        self.step_names = step_metrics(arch)
        self.reset()

    def reset(self) -> None:
        self._layer: dict[str, list[np.ndarray]] = {m: [] for m in self.layer_names}
        self._step: dict[str, list[float]] = {m: [] for m in self.step_names}
        self.n_steps = 0
        self.epoch_ends: list[int] = []

    def record(self, metrics: Mapping[str, float]) -> None:
        """Append one step. Values that are absent or not finite are stored as NaN."""
        for m in self.layer_names:
            row = np.full(self.num_layers, np.nan)
            for i in range(self.num_layers):
                v = metrics.get(f"L{i}_{m}")
                if v is not None:
                    row[i] = _finite_or_nan(v)
            self._layer[m].append(row)
        for m in self.step_names:
            self._step[m].append(_finite_or_nan(metrics.get(m)))
        self.n_steps += 1

    def end_epoch(self) -> None:
        """Mark the end of an epoch. An epoch without steps is ignored."""
        last = self.epoch_ends[-1] if self.epoch_ends else 0
        if self.n_steps > last:
            self.epoch_ends.append(self.n_steps)

    def boundaries(self) -> list[int]:
        """Epoch-end step indices, treating trailing steps as a final epoch."""
        ends = list(self.epoch_ends)
        if self.n_steps > (ends[-1] if ends else 0):
            ends.append(self.n_steps)
        return ends

    def trace(self, validation_history: Mapping[str, Sequence]) -> TrainingTrace:
        """Return the run as a :class:`TrainingTrace` with every feature-schema metric."""
        n_epochs = max(len(self.boundaries()), 1)
        layer = {m: LayerInternalTrace(np.vstack(rows) if rows
                                       else np.full((0, self.num_layers), np.nan))
                 for m, rows in self._layer.items()}
        step = {m: StepTrace(np.asarray(vals, dtype=np.float64))
                for m, vals in self._step.items()}
        val = validation_series(validation_history, self.arch)
        epoch = {m: EpochTrace(np.asarray(val.get(m, [math.nan] * n_epochs), dtype=np.float64))
                 for m in VALIDATION}
        return TrainingTrace(layer_internal=layer, step_level=step, epoch_level=epoch,
                             epoch_boundaries=self.boundaries(), arch=self.arch)


def _finite_or_nan(value: object) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def build_schema_features(recorder: StepRecorder,
                         validation_history: Mapping[str, Sequence]) -> dict[str, float]:
    """Return the fixed-length feature vector of one run, ordered as :func:`schema_columns`.

    Checks the vector length against the length formula and the column set
    against :func:`schema_columns`.
    """
    features = build_feature_vector(recorder.trace(validation_history))
    expected = schema_columns(recorder.arch)
    if set(features) != set(expected):
        missing = sorted(set(expected) - set(features))[:5]
        extra = sorted(set(features) - set(expected))[:5]
        raise AssertionError(f"feature columns differ from the feature schema: "
                             f"missing={missing} unexpected={extra}")
    return {k: features[k] for k in expected}
