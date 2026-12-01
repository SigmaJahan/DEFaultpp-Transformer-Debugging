"""Enumerate the fault-configuration grid for DEFault-bench."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any, Iterable, Sequence

from ..deform.fault_config import FaultConfiguration
from ..deform.operators import (
    OPERATORS,
    Operator,
    OperatorSearchType,
    list_operators,
)


# Subject models and tasks of the benchmark.
ENCODER_MODELS = (
    "bert-base-uncased",
    "distilbert-base-uncased",
    "roberta-base",
    "distilbert/distilroberta-base",
)
ENCODER_TASKS = ("sst2", "qnli", "rte", "mrpc", "qqp")

DECODER_MODELS = (
    "gpt2",
    "distilgpt2",
    "EleutherAI/gpt-neo-125M",
)
DECODER_TASKS = ("lambada", "ptb", "wikitext2", "openwebtext")


SEVERITY_LEVELS = ("low", "medium", "high")

# Severity label of a binary operator. A binary operator applies one fixed
# change, so it has no low, medium or high setting.
BINARY_SEVERITY = "fixed"


def severity_settings(op: Operator) -> list[tuple[str, Any]]:
    """Return one ``(severity, param_value)`` pair per distinct setting.

    Every operator grid in :mod:`deform.operators` is ordered from the
    weakest to the strongest setting. A numeric grid holds exactly the
    low, medium and high values. A categorical grid holds every listed
    item, and each item gets the severity of its position on the
    low-to-high scale, so a two-item set maps to (low, high) and a
    four-item set maps to (low, medium, medium, high). A binary operator
    yields a single setting with severity ``"fixed"`` and no parameter.
    """
    if op.search_type == OperatorSearchType.BINARY or not op.param_grid:
        return [(BINARY_SEVERITY, None)]
    grid = list(op.param_grid)
    n = len(grid)
    if n == 1:
        return [(SEVERITY_LEVELS[1], grid[0])]
    out = []
    for i, value in enumerate(grid):
        level = round(i * (len(SEVERITY_LEVELS) - 1) / (n - 1))
        out.append((SEVERITY_LEVELS[level], value))
    return out


def severity_to_param(op: Operator, severity: str):
    """Return the parameter value an operator uses at ``severity``.

    Raises:
        ValueError: when the operator has no setting at that severity, or
            when more than one categorical item shares that severity (use
            :func:`severity_settings` to enumerate those).
    """
    if op.search_type == OperatorSearchType.BINARY:
        return None
    settings = severity_settings(op)
    values = [v for s, v in settings if s == severity]
    if not values:
        raise ValueError(f"{op.op_id} has no setting at severity {severity!r}. "
                         f"Its settings are {settings}")
    if len(values) > 1:
        raise ValueError(f"{op.op_id} has {len(values)} settings at severity "
                         f"{severity!r}: {values}")
    return values[0]


@dataclass
class BenchmarkSpec:
    """Configuration grid spec for one architecture.

    Attributes:
        arch:       ``"encoder"`` or ``"decoder"``.
        models:     subject models to fine-tune.
        tasks:      downstream tasks for these models.
        operators:  operator IDs to include. Empty tuple means "all
                    operators whose scope matches ``arch``".
        layer_sets: layer-index tuples on the 1..L scale. A layered
                    operator runs once per element. The empty tuple
                    means "every block". Operators that act on a
                    model-level unit always run once with the empty
                    tuple.
        severities: severity levels to keep. Binary operators have the
                    single severity ``"fixed"`` and are always kept.
        seeds:      matched seeds shared by paired clean / faulty runs.
    """
    arch: str
    models: Sequence[str]
    tasks: Sequence[str]
    operators: Sequence[str] = ()
    layer_sets: Sequence[tuple[int, ...]] = field(default_factory=lambda: ((1,), (4,), (8,), ()))
    severities: Sequence[str] = SEVERITY_LEVELS
    seeds: Sequence[int] = (42, 123, 456, 789, 101112)

    def operator_objects(self) -> list[Operator]:
        """Resolve operator IDs to Operator instances for this scope."""
        if self.operators:
            ops = []
            for op_id in self.operators:
                op = OPERATORS.get(op_id)
                if op is None:
                    raise KeyError(f"Unknown operator id: {op_id!r}")
                if op.scope not in (self.arch, "both"):
                    raise ValueError(
                        f"Operator {op_id!r} has scope {op.scope!r}, "
                        f"incompatible with arch {self.arch!r}")
                ops.append(op)
            return ops
        return list_operators(scope=self.arch)


def enumerate_configurations(spec: BenchmarkSpec) -> Iterable[FaultConfiguration]:
    """Yield every :class:`FaultConfiguration` in the grid.

    The grid is models x tasks x operators x layer sets x settings x
    seeds, where the settings come from :func:`severity_settings`. Each
    distinct parameter value appears exactly once per layer set and
    seed. Configurations are yielded in a deterministic order.
    """
    ops = spec.operator_objects()
    wanted = set(spec.severities)
    for model, task, op in product(spec.models, spec.tasks, ops):
        layer_sets = _unique(spec.layer_sets) if op.layered else [()]
        settings = [(s, v) for s, v in severity_settings(op)
                    if s == BINARY_SEVERITY or s in wanted]
        for layers, (sev, value), seed in product(layer_sets, settings, spec.seeds):
            yield FaultConfiguration(
                model=model,
                task=task,
                operator_id=op.op_id,
                layers=tuple(layers),
                severity=sev,
                param_value=value,
                seed=seed,
            )


def _unique(layer_sets: Sequence[tuple[int, ...]]) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []
    for layers in layer_sets:
        t = tuple(layers)
        if t not in out:
            out.append(t)
    return out
