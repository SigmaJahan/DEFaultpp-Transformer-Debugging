"""Correct-class construction for DEFault-bench.

The faulty class of DEFault-bench comes from killed mutants. The *correct*
class comes from clean (unmutated) base models with label-preserving
variants, the only instances whose label is directly known.

A clean variant changes factors that should not affect task behavior:

  * the random seed,
  * the training-data order, and
  * hyperparameters within ranges that stay below the significance
    threshold.

Each variant is evaluated against its base model with the same one-sided
paired sign-flip permutation test used for killed mutants
(:func:`deform.validation.is_killed`). The test is one-sided in the
direction of degraded task performance, exactly as for mutants, so
clean variants and killed mutants share one significance test.
A variant that stays statistically indistinguishable from the base model
is retained. A variant that meets the killed criterion is discarded.

For each base model ``B`` that produces ``k`` killed mutants,
:func:`select_clean_variants` keeps ``k`` retained variants of ``B``,
which balances the faulty-to-correct ratio within each base-model
stratum.

The fine-tuning callable and the feature builder are injected by the
caller, so this module has no HuggingFace or GPU dependency and can be
unit-tested with stub callables.
"""
from __future__ import annotations

import random
from typing import Any, Callable, Iterable, Sequence

from .fault_config import CleanVariant, CorrectSample
from .validation import is_killed

# The five matched seeds of the benchmark.
MATCHED_SEEDS = (42, 123, 456, 789, 101112)


# Hyperparameter ranges for clean variants. Each variant draws one value
# per key. The ranges stay close to the shared fine-tuning setup, and
# every drawn variant is still tested against its base model, so a draw
# that moves task behavior past the kill threshold is discarded.
DEFAULT_HYPERPARAM_GRID: dict[str, Sequence[Any]] = {
    "learning_rate": (4e-5, 4.5e-5, 5e-5, 5.5e-5, 6e-5),
    "batch_size": (8, 16),
    "warmup_ratio": (0.0, 0.06, 0.1),
}


# A fine-tune callable for clean variants takes the base model name, the
# task, a seed, and a hyperparameter-override dict, and returns the test
# metric plus the features measured on that run. The override dict may
# carry ``data_seed``, the seed of the training-data order.
CleanFineTuneFn = Callable[[str, str, int, dict[str, Any]], tuple[float, dict]]
FeatureBuilderFn = Callable[[list[dict], list[dict]], dict]


def generate_clean_variants(
        model: str,
        task: str,
        n_variants: int,
        *,
        base_seed: int = 42,
        hyperparam_grid: dict[str, Sequence[Any]] | None = None,
        vary_hyperparams: bool = True,
        vary_data_order: bool = True,
        seed_step: int = 1000,
        start_index: int = 0,
) -> list[CleanVariant]:
    """Generate ``n_variants`` label-preserving variants of a base model.

    Variant ``i`` gets its own seed offset, its own data-order offset (when
    ``vary_data_order`` is set) and, when ``vary_hyperparams`` is set, one
    value per key of ``hyperparam_grid`` drawn from a generator seeded by
    the base model, the task, ``base_seed`` and ``i``. Generation is
    deterministic: the same arguments always produce the same variants.

    Args:
        model:           clean base-model name.
        task:            downstream task name.
        n_variants:      number of variants to generate.
        base_seed:       seed of the base reference run. Offsets are
                         positive multiples of ``seed_step``, so a variant
                         seed never equals a matched base seed.
        hyperparam_grid: per-key candidate values. Defaults to
                         :data:`DEFAULT_HYPERPARAM_GRID`.
        vary_hyperparams: when False, every variant uses the base
                         hyperparameters.
        vary_data_order: when False, the data order follows the run seed.
        seed_step:       spacing between variant seed offsets.
        start_index:     index of the first variant, so a caller can
                         extend an earlier batch of candidates.

    Returns:
        A list of ``n_variants`` :class:`CleanVariant` objects.
    """
    if n_variants < 0:
        raise ValueError(f"n_variants must be non-negative, got {n_variants}")
    grid = hyperparam_grid if hyperparam_grid is not None else DEFAULT_HYPERPARAM_GRID

    variants: list[CleanVariant] = []
    for i in range(start_index, start_index + n_variants):
        rng = random.Random(f"{model}|{task}|{base_seed}|{i}")
        hyperparams: dict[str, Any] = {}
        if vary_hyperparams:
            hyperparams = {key: rng.choice(list(values))
                           for key, values in grid.items() if values}
        data_seed = seed_step * (i + 1) + 500 if vary_data_order else None
        variants.append(
            CleanVariant(
                model=model,
                task=task,
                variant_seed=base_seed + seed_step * (i + 1),
                hyperparams=hyperparams,
                variant_index=i,
                data_seed=data_seed,
            )
        )
    return variants


def run_one_clean_variant(
        variant: CleanVariant,
        fine_tune: CleanFineTuneFn,
        feature_builder: FeatureBuilderFn,
        higher_is_better: bool,
        *,
        alpha: float = 0.05,
        seeds: Iterable[int] | None = None,
        base_hyperparams: dict[str, Any] | None = None,
) -> CorrectSample:
    """Run one clean variant against the base model and label it.

    For each matched seed ``s`` the base model is fine-tuned with the
    base hyperparameters and seed ``s``, and the variant is fine-tuned
    with seed ``s + variant_seed``, its data-order seed and its
    hyperparameter overrides. The sign-flip permutation test used for
    killed mutants then compares the paired metrics.

    Args:
        variant:          the :class:`CleanVariant` to run.
        fine_tune:        callable ``(model, task, seed, hyperparams) ->
                          (metric, features)``.
        feature_builder:  builds the instance from ``(base_runs,
                          variant_runs)``. The correct-class row holds the
                          features of the variant runs.
        higher_is_better: whether the task metric is accuracy-like or
                          perplexity-like.
        alpha:            kill threshold, the same value the faulty path
                          uses.
        seeds:            matched base seeds. Defaults to :data:`MATCHED_SEEDS`.
        base_hyperparams: hyperparameters of the base reference run. The
                          variant applies its own overrides on top.

    Returns:
        A :class:`CorrectSample`. ``retained`` is True only when the
        variant is statistically indistinguishable from the base model.
    """
    seed_list = list(seeds) if seeds is not None else list(MATCHED_SEEDS)
    base_hp = dict(base_hyperparams or {})

    base_metrics: list[float] = []
    variant_metrics: list[float] = []
    base_traces: list[dict] = []
    variant_traces: list[dict] = []

    for seed in seed_list:
        b_metric, b_trace = fine_tune(variant.model, variant.task, seed, base_hp)
        if not _is_finite(b_metric):
            return CorrectSample(
                variant=variant,
                rejected_reason=(
                    f"base run produced non-finite metric (seed={seed}, value={b_metric!r})"
                ),
            )
        base_metrics.append(float(b_metric))
        base_traces.append(b_trace)

        variant_hp = {**base_hp, **variant.hyperparams}
        if variant.data_seed is not None:
            variant_hp["data_seed"] = seed + variant.data_seed
        v_seed = seed + variant.variant_seed
        v_metric, v_trace = fine_tune(variant.model, variant.task, v_seed, variant_hp)
        if not _is_finite(v_metric):
            return CorrectSample(
                variant=variant,
                rejected_reason=(
                    f"variant run produced non-finite metric (seed={v_seed}, value={v_metric!r})"
                ),
            )
        variant_metrics.append(float(v_metric))
        variant_traces.append(v_trace)

    killed, p = is_killed(base_metrics, variant_metrics,
                          higher_is_better=higher_is_better, alpha=alpha)
    retained = not killed

    feature_vector = None
    reference_vector = None
    rejected_reason = ""
    if retained:
        feature_vector = feature_builder(base_traces, variant_traces)
        reference_vector = feature_builder([], base_traces)
    else:
        rejected_reason = (
            f"clean variant satisfied the killed criterion (p={p:.4f} < alpha={alpha})"
        )

    return CorrectSample(
        variant=variant,
        base_metrics=tuple(base_metrics),
        variant_metrics=tuple(variant_metrics),
        p_value=p,
        killed=killed,
        retained=retained,
        feature_vector=feature_vector,
        reference_vector=reference_vector,
        rejected_reason=rejected_reason,
    )


def select_clean_variants(
        model: str,
        task: str,
        k: int,
        fine_tune: CleanFineTuneFn,
        feature_builder: FeatureBuilderFn,
        higher_is_better: bool,
        *,
        alpha: float = 0.05,
        seeds: Sequence[int] = MATCHED_SEEDS,
        base_hyperparams: dict[str, Any] | None = None,
        hyperparam_grid: dict[str, Sequence[Any]] | None = None,
        max_candidates: int | None = None,
) -> tuple[list[CorrectSample], list[CorrectSample]]:
    """Keep ``k`` clean variants of one base model.

    Candidates are generated and tested one at a time until ``k`` of them
    are retained or ``max_candidates`` (default ``3 * k``) have been
    tried.

    Returns:
        ``(retained, candidates)``. ``retained`` holds at most ``k``
        retained samples. ``candidates`` holds every tested candidate in
        order, retained or not, for reporting.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    limit = 3 * k if max_candidates is None else max_candidates
    retained: list[CorrectSample] = []
    candidates: list[CorrectSample] = []
    index = 0
    while len(retained) < k and index < limit:
        variant = generate_clean_variants(
            model, task, 1, base_seed=seeds[0], hyperparam_grid=hyperparam_grid,
            start_index=index)[0]
        sample = run_one_clean_variant(
            variant, fine_tune, feature_builder, higher_is_better,
            alpha=alpha, seeds=seeds, base_hyperparams=base_hyperparams)
        candidates.append(sample)
        if sample.retained:
            retained.append(sample)
        index += 1
    return retained, candidates


def _is_finite(value: Any) -> bool:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return False
    return f == f and f not in (float("inf"), float("-inf"))
