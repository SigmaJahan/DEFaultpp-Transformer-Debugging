"""Fault configuration and per-mutant result types."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


SeverityLevel = str  # "low" | "medium" | "high"


@dataclass(frozen=True)
class FaultConfiguration:
    """One fault configuration C = (m, t, u, f, v, l, sigma).

    Attributes:
        model:        HuggingFace model name (e.g. ``"bert-base-uncased"``).
        task:         downstream task name (e.g. ``"sst2"``, ``"wikitext2"``).
        operator_id:  three-letter operator ID from the DEForm catalog
                      (e.g. ``"QZQ"``, ``"FCA"``).
        layers:       block indices to mutate on a 1..L scale.
                      The empty tuple means every block for a layered
                      operator and the operator's model-level unit (e.g.
                      embedding, output head) otherwise.
        severity:     ``"low"``, ``"medium"``, or ``"high"``. Maps to a
                      magnitude for numeric operators and to a discrete
                      intensity for non-numeric operators (e.g. fraction
                      of unmasked future keys for ``MCB``). Binary
                      operators carry ``"fixed"``.
        param_value:  the operator's parameter value for this run, drawn
                      from its parameter grid. ``None`` when the operator
                      takes no parameter.
        seed:         random seed shared between the paired clean and
                      faulty runs. Identical between the two so the only
                      controlled difference is the fault itself.
    """
    model: str
    task: str
    operator_id: str
    layers: tuple[int, ...]
    severity: SeverityLevel
    param_value: Any | None = None
    seed: int = 42

    def config_id(self) -> str:
        """Stable string identifier used in run logs and dataset rows."""
        layer_part = ",".join(str(i) for i in self.layers) or "all"
        param_part = "_p" + str(self.param_value) if self.param_value is not None else ""
        return (f"{self.operator_id}_l{layer_part}_s{self.severity}"
                f"{param_part}_seed{self.seed}_{self.model}_{self.task}")


@dataclass(frozen=True)
class CleanVariant:
    """One label-preserving perturbation of a clean base model.

    The *correct* class of DEFault-bench is drawn from unmutated base
    models, the only instances whose label is directly known. To keep a
    classifier from learning model-specific artifacts of a single clean
    run per base model, a variant holds the base model fixed and changes
    only factors that should not change task behavior. These are the
    random seed, the training-data order, and hyperparameters within
    ranges below the significance threshold. A variant that stays
    statistically indistinguishable from the base model is retained as a
    *correct* sample. A variant that meets the killed criterion is
    discarded.

    Attributes:
        model:         HuggingFace model name (the clean base model).
        task:          downstream task name.
        variant_seed:  offset added to each matched seed ``s``. The
                       variant run paired with base seed ``s`` uses seed
                       ``s + variant_seed``.
        hyperparams:   hyperparameter overrides applied to this variant
                       (e.g. ``{"learning_rate": 4e-5}``). Empty means the
                       base hyperparameters.
        variant_index: index of this variant among the variants generated
                       for the same base model, used for stratification
                       and stable IDs.
        data_seed:     offset added to each matched seed to give the
                       data-order seed of the variant run. ``None`` keeps
                       the data order tied to the run seed.
    """
    model: str
    task: str
    variant_seed: int
    hyperparams: dict[str, Any] = field(default_factory=dict)
    variant_index: int = 0
    data_seed: int | None = None

    def config_id(self) -> str:
        """Stable string identifier used in run logs and dataset rows."""
        hp = "_".join(f"{k}{v}" for k, v in sorted(self.hyperparams.items()))
        hp_part = f"_{hp}" if hp else ""
        data_part = f"_data{self.data_seed}" if self.data_seed is not None else ""
        return (f"clean_v{self.variant_index}_seed{self.variant_seed}{data_part}"
                f"{hp_part}_{self.model}_{self.task}")


@dataclass
class CorrectSample:
    """Outcome of one clean variant after paired training and the
    sign-flip permutation test against the base model.

    A clean variant is retained as a *correct* sample only when it is
    statistically indistinguishable from the base model (``killed`` is
    False). A variant that satisfies the killed criterion is discarded,
    the same rule the faulty path uses in reverse.

    Attributes:
        variant:          the originating :class:`CleanVariant`.
        base_metrics:     per-seed test-set scores from the base-model
                          runs. Same metric as the faulty path (accuracy
                          for encoders, log-perplexity for decoders).
        variant_metrics:  per-seed test-set scores from the perturbed
                          variant runs.
        p_value:          one-sided sign-flip permutation p-value.
        killed:           True if the variant differs significantly from
                          the base model (``p_value < alpha``). A retained
                          correct sample has ``killed=False``.
        retained:         True if this variant is kept as a correct
                          sample (i.e. ``not killed``).
        feature_vector:   the labeled fixed-length instance for the
                          diagnostic model: the features measured on the
                          variant runs, averaged over seeds. ``None`` if
                          discarded.
        reference_vector: the features of the base runs the variant was
                          tested against, averaged over seeds.
        rejected_reason:  short string explaining a discard; empty when
                          retained.
    """
    variant: CleanVariant
    base_metrics: tuple[float, ...] = field(default_factory=tuple)
    variant_metrics: tuple[float, ...] = field(default_factory=tuple)
    p_value: float | None = None
    killed: bool = False
    retained: bool = False
    feature_vector: dict | None = None
    reference_vector: dict | None = None
    rejected_reason: str = ""


@dataclass
class Mutant:
    """Outcome of one fault configuration after paired training and the
    sign-flip permutation test.

    Attributes:
        config:           the original :class:`FaultConfiguration`.
        clean_metrics:    per-seed test-set scores from the clean (no-fault)
                          runs. Accuracy for encoder classification, log
                          perplexity for decoder language modeling.
        faulty_metrics:   per-seed test-set scores from the matched faulty
                          runs.
        p_value:          one-sided sign-flip permutation p-value. The
                          floor at n=5 seeds is 1 / 2^5 ≈ 0.031.
        killed:           True if ``p_value < alpha`` (default 0.05).
        feature_vector:   the labeled fixed-length instance: the features
                          measured on the faulty runs, averaged over
                          seeds. ``None`` if the mutant was discarded by
                          the structural verifier before training.
        reference_vector: the features of the matched clean runs (same
                          model, task and seeds), averaged over seeds.
        labels:           dict with detection / category / root-cause
                          labels for this instance (only populated when
                          ``killed=True`` and ``feature_vector`` is set).
        rejected_reason:  short string explaining why a mutant was
                          discarded by the structural verifier; empty if
                          the configuration ran successfully.
    """
    config: FaultConfiguration
    clean_metrics: tuple[float, ...] = field(default_factory=tuple)
    faulty_metrics: tuple[float, ...] = field(default_factory=tuple)
    p_value: float | None = None
    killed: bool = False
    feature_vector: dict | None = None
    reference_vector: dict | None = None
    labels: dict | None = None
    rejected_reason: str = ""
