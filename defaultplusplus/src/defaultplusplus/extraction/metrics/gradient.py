"""GradientMetrics: the 21 gradient metrics of the feature schema.

Component metrics, for each component ``c`` in attn, ffn, layernorm,
qkv and emb:

  grad_norm_{c}      L2 norm of the gradient of the component's
                     parameters, averaged over layers
  update_ratio_{c}   ||theta_t - theta_{t-1}|| / ||theta_{t-1}|| of the
                     component's parameters, averaged over layers
  update_active_{c}  fraction of layers whose component received a
                     gradient with squared norm above
                     ``grad_activity_threshold``

Global metrics computed here:

  grad_norm_total    L2 norm of the full gradient
  grad_zero_ratio    fraction of gradient entries with magnitude below
                     ``grad_activity_threshold``
  gradient_vanish    1 when grad_norm_total < ``grad_vanish_threshold``
  gradient_explode   1 when grad_norm_total > ``grad_explode_threshold``

``grad_noise_scale`` and ``gradient_variance`` need a window of steps and
are computed by :class:`MetricCollector`. The update ratio needs the
previous parameters, so it is missing on the first step.

Gradients are read when :meth:`GradientMetrics.collect` runs, or earlier
through :meth:`GradientMetrics.capture` when the training loop clears
them before the step is recorded (the HuggingFace ``Trainer`` does).
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional

import torch

from .base import MetricModule
from ..inspector import ModelInspector
from ...config import ExtractionConfig

COMPONENTS = {"attn": "attention", "ffn": "ffn", "layernorm": "layernorm",
              "qkv": "qkv", "emb": "embedding"}
_LAYER_GROUP_RE = re.compile(r"^layer(\d+)_(attention|ffn|layernorm|qkv)$")


class GradientMetrics(MetricModule):
    """Gradient norms, update ratios and update activity per component."""

    def __init__(self, inspector: ModelInspector, config: Optional[ExtractionConfig] = None):
        super().__init__(inspector)
        cfg = config or ExtractionConfig()
        self.grad_vanish_threshold = cfg.grad_vanish_threshold
        self.grad_explode_threshold = cfg.grad_explode_threshold
        self.grad_activity_threshold = cfg.grad_activity_threshold
        self._previous_params: Dict[str, torch.Tensor] = {}
        self._param_groups: Optional[Dict[str, List[str]]] = None
        self._pending: Optional[Dict[str, float]] = None

    def capture(self, model: torch.nn.Module) -> None:
        """Read the current gradients now for use by the next :meth:`collect`."""
        with torch.no_grad():
            self._pending = self._gradient_metrics(model, self._groups_of(model))

    def _groups_of(self, model: torch.nn.Module) -> Dict[str, List[str]]:
        """Map each parameter name to the parameter groups that contain it."""
        if self._param_groups is None:
            groups = self.inspector.get_parameter_groups()
            mapping: Dict[str, List[str]] = {}
            for name, _ in model.named_parameters():
                hits = [g for g, patterns in groups.items()
                        if any(name == p or name.startswith(p + ".") for p in patterns)]
                mapping[name] = hits
            self._param_groups = mapping
        return self._param_groups

    def collect(
        self,
        *,
        model: Optional[torch.nn.Module] = None,
        **kwargs,
    ) -> Dict[str, float]:
        if model is None:
            return {}
        with torch.no_grad():
            groups_of = self._groups_of(model)
            if self._pending is not None:
                metrics = dict(self._pending)
                self._pending = None
            else:
                metrics = self._gradient_metrics(model, groups_of)
            metrics.update(self._update_ratios(model, groups_of))
        return metrics

    @staticmethod
    def _component_means(per_group: Dict[str, float], prefix: str) -> Dict[str, float]:
        out: Dict[str, float] = {}
        by_comp: Dict[str, List[float]] = {c: [] for c in COMPONENTS.values()}
        for group, value in per_group.items():
            m = _LAYER_GROUP_RE.match(group)
            if m:
                by_comp[m.group(2)].append(value)
            elif group == "embedding":
                by_comp["embedding"].append(value)
        for short, real in COMPONENTS.items():
            vals = [v for v in by_comp[real] if math.isfinite(v)]
            if vals:
                out[f"{prefix}_{short}"] = float(sum(vals) / len(vals))
        return out

    def _gradient_metrics(self, model: torch.nn.Module,
                          groups_of: Dict[str, List[str]]) -> Dict[str, float]:
        total_sq = 0.0
        group_sq: Dict[str, float] = {}
        total_elems = 0
        zero_elems = 0
        seen = False
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            seen = True
            grad = param.grad.detach()
            gsq = float(grad.float().pow(2).sum().item())
            total_sq += gsq
            zero_elems += int((grad.abs() < self.grad_activity_threshold).sum().item())
            total_elems += grad.numel()
            for g in groups_of.get(name, ()):
                group_sq[g] = group_sq.get(g, 0.0) + gsq
        if not seen:
            return {}

        for g in self._all_groups(groups_of):
            group_sq.setdefault(g, 0.0)
        norms = {g: math.sqrt(v) for g, v in group_sq.items()}
        active = {g: 1.0 if v > self.grad_activity_threshold else 0.0
                  for g, v in group_sq.items()}

        metrics = self._component_means(norms, "grad_norm")
        metrics.update(self._component_means(active, "update_active"))
        total = math.sqrt(total_sq)
        metrics["grad_norm_total"] = total
        metrics["grad_zero_ratio"] = float(zero_elems / total_elems) if total_elems else 0.0
        metrics["gradient_vanish"] = 1.0 if total < self.grad_vanish_threshold else 0.0
        metrics["gradient_explode"] = 1.0 if total > self.grad_explode_threshold else 0.0
        return metrics

    @staticmethod
    def _all_groups(groups_of: Dict[str, List[str]]) -> set:
        out = set()
        for gs in groups_of.values():
            out.update(gs)
        return out

    def _update_ratios(self, model: torch.nn.Module,
                       groups_of: Dict[str, List[str]]) -> Dict[str, float]:
        first = not self._previous_params
        delta_sq: Dict[str, float] = {}
        weight_sq: Dict[str, float] = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            current = param.detach().to(device="cpu", dtype=torch.float32).clone()
            previous = self._previous_params.get(name)
            self._previous_params[name] = current
            if first or previous is None or previous.shape != current.shape:
                continue
            d = float((current - previous).pow(2).sum().item())
            w = float(previous.pow(2).sum().item())
            for g in groups_of.get(name, ()):
                delta_sq[g] = delta_sq.get(g, 0.0) + d
                weight_sq[g] = weight_sq.get(g, 0.0) + w
        if first:
            return {}
        ratios = {g: math.sqrt(delta_sq[g]) / math.sqrt(weight_sq[g])
                  for g in delta_sq if weight_sq.get(g, 0.0) > 0}
        return self._component_means(ratios, "update_ratio")
