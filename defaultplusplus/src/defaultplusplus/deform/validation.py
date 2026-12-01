"""Mutation-validation: structural verifier and sign-flip kill test.

DEForm validates each generated mutant in two stages:

  1. Structural verifier (this file). For static faults we check that
     the parameter difference is restricted to the targeted unit and
     layer set, and that its magnitude matches the configured severity
     within a small relative tolerance. For dynamic faults we check
     that the wrapped forward is attached only to the intended call
     sites and that the original forward is restored after the context
     manager exits. Configurations that fail any check
     are excluded as structurally invalid before any training runs.

  2. Statistical mutation killing (this file). We pair clean and faulty
     fine-tuning runs over n=5 matched seeds and apply an exact
     one-sided sign-flip permutation test to the per-seed deltas. Five
     matched seeds is the smallest n that admits an exact one-sided
     test at alpha = 0.05, with a minimum p-value of 1 / 2^5 ≈ 0.031.
     A mutant is killed when ``p_value < alpha``.

The file also computes the two benchmark summaries built on the kill
test: the mutation score of each operator and the false-positive
rate of the kill test on clean-versus-clean pairs.

The verifier checks the injector itself. The kill test asks whether the
resulting behavioral change is statistically detectable.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence, Union

import torch
import torch.nn as nn


def _callable_identity(fn):
    """Stable identity for bound methods and plain callables."""
    return (getattr(fn, "__self__", None), getattr(fn, "__func__", fn))


# ─────────────────────────────────────────────────────────────────────────
# Structural verifier
# ─────────────────────────────────────────────────────────────────────────
@dataclass
class VerificationResult:
    """Outcome of a structural verifier run.

    Attributes:
        ok:        True if the configuration passed all checks.
        message:   short reason string. Empty when ``ok=True``.
        diff_norm: Frobenius norm of the parameter difference for static
                   faults (zero for dynamic faults).
    """
    ok: bool
    message: str = ""
    diff_norm: float = 0.0


class StructuralVerifier:
    """Sanity-check for a fault injector.

    The verifier compares snapshots of the model before and after
    injection. For static faults it confirms which parameters changed.
    For dynamic faults it confirms which ``forward`` methods were
    rebound. It then runs the injector's exit and checks full
    restoration.
    """

    def __init__(self, parameter_tolerance: float = 1e-6):
        """Create a verifier.

        Args:
            parameter_tolerance: relative tolerance used when comparing
                pre- and post-restore parameter tensors. Floating-point
                rounding from the clone-and-restore round trip is
                bounded by this value.
        """
        self.parameter_tolerance = parameter_tolerance

    def verify_static(self,
                      model: nn.Module,
                      injector,
                      expected_param_names: Sequence[str],
                      expected_severity: Union[float, Callable[[str, torch.Tensor],
                                                               float | None], None] = None
                      ) -> VerificationResult:
        """Verify that a static fault touches only the expected parameters.

        Args:
            model:               the model the injector will mutate.
            injector:            an unentered ``StaticFault``.
            expected_param_names: dotted names of parameters that the
                                  injector is allowed to change. Any
                                  change outside this set fails the
                                  check.
            expected_severity:   expected relative change
                                  ``||theta' - theta|| / ||theta||`` of
                                  every changed parameter. A float applies
                                  to every parameter. A callable receives
                                  the parameter name and its value before
                                  injection and returns the expected value,
                                  or ``None`` when the severity does not fix
                                  the magnitude (random re-initialization).
                                  ``None`` skips the magnitude check.
        """
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        with injector:
            diffs: dict[str, float] = {}
            for name, p in model.named_parameters():
                d = (p.detach() - before[name]).norm().item()
                if d > 0:
                    diffs[name] = d

            unexpected = set(diffs) - set(expected_param_names)
            if unexpected:
                return VerificationResult(
                    ok=False,
                    message=f"Unexpected parameter changes: {sorted(unexpected)}",
                    diff_norm=sum(diffs.values()),
                )

            # A static fault that should change parameters but changed none
            # is rejected, so the kill test never compares two identical
            # models.
            if expected_param_names and not diffs:
                return VerificationResult(
                    ok=False,
                    message=("Static fault produced no parameter change "
                             f"despite {len(expected_param_names)} expected "
                             "target(s)."),
                )

            if expected_severity is not None:
                params = dict(model.named_parameters())
                for name in diffs:
                    expected = (expected_severity(name, before[name])
                                if callable(expected_severity) else float(expected_severity))
                    if expected is None:
                        continue
                    ref = before[name].double().norm().item()
                    if ref == 0.0:
                        continue
                    change = (params[name].detach().double() - before[name].double()).norm().item()
                    rel = change / ref
                    if not math.isclose(rel, expected,
                                        rel_tol=self.parameter_tolerance,
                                        abs_tol=self.parameter_tolerance):
                        return VerificationResult(
                            ok=False,
                            message=(f"Severity mismatch on {name}: relative magnitude "
                                     f"{rel:.7g} vs expected {expected:.7g}"),
                            diff_norm=change,
                        )

        # After exit: confirm restoration.
        for name, p in model.named_parameters():
            d = (p.detach() - before[name]).norm().item()
            if d > self.parameter_tolerance:
                return VerificationResult(
                    ok=False,
                    message=f"Parameter not restored after exit: {name}",
                    diff_norm=d,
                )
        return VerificationResult(ok=True, diff_norm=sum(diffs.values()))

    def verify_dynamic(self,
                       model: nn.Module,
                       injector,
                       expected_modules: Sequence[nn.Module]
                       ) -> VerificationResult:
        """Verify that a dynamic fault wraps only the expected modules."""
        before_forwards = {id(m): _callable_identity(m.forward) for m in expected_modules}
        # Snapshot forwards across the whole model so we can detect
        # accidental rebinds outside the expected set.
        all_forwards = {id(m): _callable_identity(m.forward) for m in model.modules()}

        with injector:
            wrapped_outside: list[str] = []
            for m in model.modules():
                if id(m) in before_forwards:
                    continue
                if all_forwards.get(id(m)) != _callable_identity(m.forward):
                    wrapped_outside.append(m.__class__.__name__)
            if wrapped_outside:
                return VerificationResult(
                    ok=False,
                    message=("Forward rebound on unintended modules: "
                            f"{sorted(set(wrapped_outside))}"))

            for m in expected_modules:
                if before_forwards[id(m)] == _callable_identity(m.forward):
                    return VerificationResult(
                        ok=False,
                        message=("Expected forward to be wrapped on "
                                 f"{m.__class__.__name__}, but it was unchanged."))

        # After exit: forwards restored.
        for m in expected_modules:
            if before_forwards[id(m)] != _callable_identity(m.forward):
                return VerificationResult(
                    ok=False,
                    message=(f"Forward not restored on "
                             f"{m.__class__.__name__} after exit."))
        return VerificationResult(ok=True)


# ─────────────────────────────────────────────────────────────────────────
# Sign-flip permutation test
# ─────────────────────────────────────────────────────────────────────────
def sign_flip_permutation_test(clean: Sequence[float],
                               faulty: Sequence[float],
                               higher_is_better: bool) -> float:
    """Exact one-sided sign-flip permutation test on per-seed deltas.

    This is the kill-test p-value, ``p-value(A_N, A_M)``. For each of the
    n paired seeds, compute the degradation

        d_i = clean_i - faulty_i          if higher_is_better
              faulty_i - clean_i          otherwise

    so that a positive mean delta means "the fault degraded the metric."
    Under the null hypothesis that the fault has no effect on the
    metric, each per-seed sign is exchangeable, so we enumerate all 2^n
    sign flips of the deltas and count how many give a mean greater than
    or equal to the observed mean. The p-value is that count divided by
    2^n.

    With n = 5 matched seeds the floor is 1 / 2^5 ≈ 0.031, which is the
    smallest design that admits an exact one-sided test at alpha = 0.05.

    Args:
        clean:            per-seed metric values from the clean runs.
        faulty:           per-seed metric values from the matched faulty
                          runs. Must have the same length and ordering
                          as ``clean``.
        higher_is_better: True for accuracy-style metrics where a fault
                          that lowers the value is the failure mode.
                          False for perplexity / loss where a fault
                          that raises the value is the failure mode.

    Returns:
        One-sided p-value in [1 / 2^n, 1.0].
    """
    if len(clean) != len(faulty):
        raise ValueError(f"clean ({len(clean)}) and faulty ({len(faulty)}) "
                         "must have the same number of seeds")
    n = len(clean)
    if n < 1:
        raise ValueError("at least one paired seed is required")

    sign = 1.0 if higher_is_better else -1.0
    deltas = [sign * (c - f) for c, f in zip(clean, faulty)]
    observed = sum(deltas) / n

    # Enumerate all 2^n sign flips.
    extreme_count = 0
    total = 0
    for flips in itertools.product((1, -1), repeat=n):
        total += 1
        permuted_mean = sum(s * d for s, d in zip(flips, deltas)) / n
        if permuted_mean >= observed:
            extreme_count += 1

    return extreme_count / total


def is_killed(clean: Sequence[float],
              faulty: Sequence[float],
              higher_is_better: bool,
              alpha: float = 0.05) -> tuple[bool, float]:
    """Decide whether a mutant is killed under the sign-flip test.

    Returns:
        Tuple ``(killed, p_value)``. ``killed`` is True if and only if
        ``p_value < alpha``.
    """
    p = sign_flip_permutation_test(clean, faulty, higher_is_better=higher_is_better)
    return (p < alpha, p)


# ─────────────────────────────────────────────────────────────────────────
# Mutation score and clean-versus-clean false-positive rate
# ─────────────────────────────────────────────────────────────────────────
def mutation_score(results: Iterable[tuple[str, bool]]) -> dict:
    """Mutation score of each operator and their average.

    ``MS(MO) = |{c in MO : isKilled(N, M_c, TestS)}| / |MO|``, where ``MO``
    is the set of injected configurations of an operator that completed
    the kill test. The overall score is the average of ``MS(MO)`` across
    operators.

    Args:
        results: ``(operator_id, killed)`` for every configuration that
                 passed structural verification and finished all seeds.

    Returns:
        ``{"per_operator": {op: {"killed", "total", "score"}},
        "overall": float | None}``. ``overall`` is ``None`` when no
        configuration completed.
    """
    per: dict[str, dict] = {}
    for op_id, killed in results:
        entry = per.setdefault(op_id, {"killed": 0, "total": 0})
        entry["total"] += 1
        entry["killed"] += int(bool(killed))
    for entry in per.values():
        entry["score"] = entry["killed"] / entry["total"]
    overall = (sum(e["score"] for e in per.values()) / len(per)) if per else None
    return {"per_operator": dict(sorted(per.items())), "overall": overall}


def clean_false_positive_rate(pairs: Iterable[tuple[Sequence[float], Sequence[float]]],
                              higher_is_better: bool | Sequence[bool],
                              alpha: float = 0.05) -> dict:
    """Rate at which the kill test flags clean-versus-clean pairs.

    Each pair holds the per-seed metrics of two clean runs of the same
    base model that differ only in random seed. The rate is the number of
    pairs that ``is_killed`` flags over all eligible pairs. Callers pass
    every eligible pair, before any clean variant is selected or
    discarded, so the count does not condition on the outcome.

    Args:
        pairs:            ``(clean_a, clean_b)`` per-seed metric sequences.
        higher_is_better: metric direction, one value for all pairs or one
                          per pair.
        alpha:            kill threshold, the same as for mutants.

    Returns:
        ``{"flagged", "eligible", "rate"}``. ``rate`` is ``None`` when no
        pair is eligible.
    """
    pairs = list(pairs)
    directions = ([bool(higher_is_better)] * len(pairs)
                  if isinstance(higher_is_better, bool) else list(higher_is_better))
    if len(directions) != len(pairs):
        raise ValueError("higher_is_better must give one direction per pair")
    flagged = 0
    for (a, b), hib in zip(pairs, directions):
        killed, _p = is_killed(a, b, higher_is_better=hib, alpha=alpha)
        flagged += int(killed)
    return {"flagged": flagged, "eligible": len(pairs),
            "rate": (flagged / len(pairs)) if pairs else None}
