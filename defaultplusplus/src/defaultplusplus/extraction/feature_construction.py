"""Build the fixed-length feature vector consumed by the diagnostic model.

Raw measurements of one training run come in four families.

  layer-internal metrics  per layer at each training step (attention
                          entropy, padding mass, head similarity, head
                          usage, attention rank, cross-example leakage,
                          future mass, pre-softmax score, FFN output
                          norm, LayerNorm scale norm and post-norm
                          distribution, residual cosine similarity, CKA
                          layer similarity, QKV alignment).
  gradient metrics        per parameterized component and globally at
                          each training step (gradient norm, update
                          ratio, update activity, global gradient
                          statistics).
  behavioral metrics      whole-model at each training step (embedding
                          norm and token-level variance, positional
                          sensitivity, loss, gradient norm volatility,
                          step time, peak memory, prediction confidence,
                          output entropy, margin, and for decoders the
                          cache hidden similarity and cache distribution
                          divergence).
  validation metrics      whole-model at each validation checkpoint
                          (task accuracy or perplexity, calibration
                          error).

The construction aggregates these measurements in three stages, in this
order.

  1. Layer aggregation. At every step each layer-internal metric is
     reduced across layers to A_l = 5 statistics: ``layer_early_mean``,
     ``layer_early_std``, ``layer_mid_mean``, ``layer_mid_std`` and
     ``final_layer_value``. The early band is the first third of the
     layers, the mid band the second third, and ``final_layer_value``
     is the value at the last layer. With one or two layers the bands
     overlap (see ``_band_indices``). These per-step statistics are
     merged with the gradient and behavioral metrics of the same step.

  2. Epoch-level summary. Each step-level sequence is reduced within an
     epoch to A_e = 3 statistics: ``epoch_mean``, ``epoch_std`` and
     ``epoch_burst``, the 95th percentile of the step values.

  3. Training-phase summary. The sequence of epoch values is split into
     early, mid and final thirds of the run and reduced to A_p = 5
     statistics: ``phase_early_mean``, ``phase_mid_mean``,
     ``phase_final_mean``, ``phase_final_value`` (the last epoch) and
     ``phase_slope`` (the least-squares slope of the three phase means).
     Validation metrics enter at this stage, one value per validation
     checkpoint.

The length of the result is
``A_p * (A_e * (A_l * C_int + C_opt + C_train) + C_eval)``, which is
1,600 for encoders and 1,705 for decoders before the CV filter.

Missing measurements are NaN. Every statistic ignores NaN values and is
NaN when no finite value is available.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

ARCH_ENCODER = "encoder"
ARCH_DECODER = "decoder"

A_LAYER = 5
A_EPOCH = 3
A_PHASE = 5
C_INT = {ARCH_ENCODER: 15, ARCH_DECODER: 16}
C_OPT = 21
C_TRAIN = {ARCH_ENCODER: 10, ARCH_DECODER: 12}
C_EVAL = 2
EXPECTED_FEATURE_DIMS = {
    arch: A_PHASE * (A_EPOCH * (A_LAYER * C_INT[arch] + C_OPT + C_TRAIN[arch]) + C_EVAL)
    for arch in (ARCH_ENCODER, ARCH_DECODER)
}
STEP_METRIC_COUNTS = {
    arch: C_OPT + C_TRAIN[arch]
    for arch in (ARCH_ENCODER, ARCH_DECODER)
}

LAYER_SUMMARIES = ("layer_early_mean", "layer_early_std", "layer_mid_mean",
                   "layer_mid_std", "final_layer_value")
EPOCH_STATS = ("epoch_mean", "epoch_std", "epoch_burst")
PHASE_STATS = ("phase_early_mean", "phase_mid_mean", "phase_final_mean",
               "phase_final_value", "phase_slope")
BURST_PERCENTILE = 95.0


# ── Per-metric typed traces ──────────────────────────────────────────────
@dataclass
class LayerInternalTrace:
    """Layer-internal metric over the course of one training run.

    ``values`` has shape ``(n_steps, n_layers)``. Missing cells are NaN.
    """
    values: np.ndarray

    def __post_init__(self) -> None:
        arr = np.asarray(self.values, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError("LayerInternalTrace.values must be 2-D "
                             "(n_steps, n_layers); got shape "
                             f"{arr.shape}")
        self.values = arr


@dataclass
class StepTrace:
    """Whole-model metric per training step, shape ``(n_steps,)``."""
    values: np.ndarray

    def __post_init__(self) -> None:
        arr = np.asarray(self.values, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError("StepTrace.values must be 1-D (n_steps,); "
                             f"got shape {arr.shape}")
        self.values = arr


@dataclass
class EpochTrace:
    """Whole-model metric per validation checkpoint, shape ``(n_checkpoints,)``."""
    values: np.ndarray

    def __post_init__(self) -> None:
        arr = np.asarray(self.values, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError("EpochTrace.values must be 1-D (n_epochs,); "
                             f"got shape {arr.shape}")
        self.values = arr


@dataclass
class TrainingTrace:
    """Bundle of all metric traces for one fine-tuning run.

    Each dict maps a metric name to its typed trace. ``epoch_boundaries``
    gives the step index at the end of each epoch (length ``n_epochs``).
    When ``arch`` is set, :func:`build_feature_vector` checks the output
    length against the feature-vector length formula.
    """
    layer_internal: dict[str, LayerInternalTrace]
    step_level: dict[str, StepTrace]
    epoch_level: dict[str, EpochTrace]
    epoch_boundaries: Sequence[int]
    arch: str | None = None


# ── Statistics ───────────────────────────────────────────────────────────
def _band_indices(n: int) -> tuple[range, range, range]:
    """Split ``range(n)`` into early, mid and final thirds.

    With fewer than three items no band is left empty: one item forms
    all three bands, and with two items the early band is the first,
    the final band the second, and the mid band both.
    """
    if n <= 0:
        return range(0), range(0), range(0)
    if n == 1:
        return range(0, 1), range(0, 1), range(0, 1)
    if n == 2:
        return range(0, 1), range(0, 2), range(1, 2)
    third = n // 3
    return range(0, third), range(third, 2 * third), range(2 * third, n)


def _finite(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    return arr[np.isfinite(arr)]


def _mean(arr: np.ndarray) -> float:
    vals = _finite(arr)
    return float(vals.mean()) if vals.size else float("nan")


def _std(arr: np.ndarray) -> float:
    vals = _finite(arr)
    return float(vals.std()) if vals.size else float("nan")


def _percentile(arr: np.ndarray, q: float) -> float:
    vals = _finite(arr)
    return float(np.percentile(vals, q)) if vals.size else float("nan")


def _slope(values: Sequence[float]) -> float:
    """Least-squares slope of ``values`` against their index."""
    y = np.asarray(values, dtype=np.float64)
    x = np.arange(y.size, dtype=np.float64)
    mask = np.isfinite(y)
    if mask.sum() < 2:
        return float("nan")
    x = x[mask]
    y = y[mask]
    denom = ((x - x.mean()) ** 2).sum()
    return float(((x - x.mean()) * (y - y.mean())).sum() / denom)


def aggregate_layer_internal_by_step(trace: LayerInternalTrace) -> dict[str, np.ndarray]:
    """Reduce layer values to the five layer-band statistics at every step."""
    arr = trace.values
    n_steps, n_layers = arr.shape
    early, mid, _late = _band_indices(n_layers)

    def per_step(cols: range, fn) -> np.ndarray:
        if not cols:
            return np.full(n_steps, np.nan)
        sub = np.where(np.isfinite(arr[:, list(cols)]), arr[:, list(cols)], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.asarray(fn(sub, axis=1), dtype=np.float64)

    final = arr[:, n_layers - 1] if n_layers else np.full(n_steps, np.nan)
    return {
        "layer_early_mean": per_step(early, np.nanmean),
        "layer_early_std": per_step(early, np.nanstd),
        "layer_mid_mean": per_step(mid, np.nanmean),
        "layer_mid_std": per_step(mid, np.nanstd),
        "final_layer_value": np.asarray(final, dtype=np.float64),
    }


def aggregate_epoch_summary(values: np.ndarray) -> dict[str, float]:
    """Reduce the step values of one epoch to the three epoch statistics."""
    return {
        "epoch_mean": _mean(values),
        "epoch_std": _std(values),
        "epoch_burst": _percentile(values, BURST_PERCENTILE),
    }


def aggregate_training_phase(per_epoch: Sequence[float]) -> dict[str, float]:
    """Reduce a per-epoch sequence to the five training-phase statistics."""
    arr = np.asarray(per_epoch, dtype=np.float64)
    early, mid, late = _band_indices(arr.size)
    band_means = [_mean(arr[list(b)]) if b else float("nan") for b in (early, mid, late)]
    last = float(arr[-1]) if arr.size and np.isfinite(arr[-1]) else float("nan")
    return {
        "phase_early_mean": band_means[0],
        "phase_mid_mean": band_means[1],
        "phase_final_mean": band_means[2],
        "phase_final_value": last,
        "phase_slope": _slope(band_means),
    }


def expected_feature_dim(arch: str) -> int:
    """Return the raw pre-filtering feature dimension from the feature-vector length formula."""
    _validate_arch(arch)
    return EXPECTED_FEATURE_DIMS[arch]


def assert_feature_dim_invariants(arch: str,
                                  features: dict[str, float] | None = None) -> int:
    """Assert the feature-vector length constants and, optionally, the vector length."""
    _validate_arch(arch)
    expected = EXPECTED_FEATURE_DIMS[arch]
    recomputed = A_PHASE * (
        A_EPOCH * (A_LAYER * C_INT[arch] + C_OPT + C_TRAIN[arch]) + C_EVAL
    )
    if expected != recomputed:
        raise AssertionError(
            f"feature-vector length constants inconsistent for {arch}: "
            f"{expected} != {recomputed}"
        )
    if features is not None and len(features) != expected:
        raise AssertionError(
            f"{arch} feature vector has {len(features)} keys; expected {expected}"
        )
    return expected


def _validate_arch(arch: str) -> None:
    if arch not in EXPECTED_FEATURE_DIMS:
        raise ValueError(f"arch must be 'encoder' or 'decoder'; got {arch!r}")


# ── Feature builder ──────────────────────────────────────────────────────
def build_feature_vector(trace: TrainingTrace) -> dict[str, float]:
    """Assemble the fixed-length feature vector from one training trace.

    Output keys:

        {metric}__{layer_summary}__{epoch_stat}__{phase_stat}   layer-internal
        {metric}__{epoch_stat}__{phase_stat}                    step-level
        {metric}__{phase_stat}                                  validation

    with the statistic names in :data:`LAYER_SUMMARIES`,
    :data:`EPOCH_STATS` and :data:`PHASE_STATS`. Identical traces give
    identical key orders. When ``trace.arch`` is set, the length is
    checked against the feature-vector length formula.
    """
    out: dict[str, float] = {}
    boundaries = list(trace.epoch_boundaries)

    for name, t in sorted(trace.layer_internal.items()):
        for layer_stat, values in aggregate_layer_internal_by_step(t).items():
            per_epoch = _summarize_steps_by_epoch(values, boundaries)
            for epoch_stat in EPOCH_STATS:
                phase = aggregate_training_phase([es[epoch_stat] for es in per_epoch])
                for pstat in PHASE_STATS:
                    out[f"{name}__{layer_stat}__{epoch_stat}__{pstat}"] = phase[pstat]

    for name, t in sorted(trace.step_level.items()):
        per_epoch = _summarize_steps_by_epoch(t.values, boundaries)
        for epoch_stat in EPOCH_STATS:
            phase = aggregate_training_phase([es[epoch_stat] for es in per_epoch])
            for pstat in PHASE_STATS:
                out[f"{name}__{epoch_stat}__{pstat}"] = phase[pstat]

    for name, t in sorted(trace.epoch_level.items()):
        phase = aggregate_training_phase(t.values)
        for pstat in PHASE_STATS:
            out[f"{name}__{pstat}"] = phase[pstat]

    if trace.arch is not None:
        assert_feature_dim_invariants(trace.arch, out)
    return out


def _summarize_steps_by_epoch(values: np.ndarray,
                              boundaries: Sequence[int]
                              ) -> list[dict[str, float]]:
    """Split ``values`` at the epoch-end step indices and summarize each epoch."""
    values = np.asarray(values, dtype=np.float64)
    if len(boundaries) == 0:
        return [aggregate_epoch_summary(values)]
    starts = [0] + list(boundaries[:-1])
    return [aggregate_epoch_summary(values[s:e]) for s, e in zip(starts, boundaries)]
