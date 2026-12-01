"""LogitMetrics: output-head behavior, and the calibration error used at validation.

Per training step, over the positions that carry a label (all positions
when no labels are given):

  logit_confidence_mean  mean maximum softmax probability
  logit_entropy          mean entropy of the softmax distribution
  logit_margin_mean      mean of (logit of the true class) minus (largest
                         logit of any other class). Needs labels.

Causal-LM logits of shape ``(batch, seq, vocab)`` are compared with the
labels shifted by one position, the same way the model computes its loss.

:class:`CalibrationAccumulator` computes the expected calibration error
(Guo et al., 2017) over a whole validation pass with equal-width
confidence bins.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from .base import MetricModule, _extract_logits
from ..inspector import ModelInspector
from ...config import ExtractionConfig


def flatten_predictions(logits: torch.Tensor,
                        labels: Optional[torch.Tensor],
                        attention_mask: Optional[torch.Tensor] = None,
                        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Return ``(n, classes)`` logits and ``(n,)`` labels at labelled positions.

    For 3-D causal-LM logits the logit at position ``t`` predicts the
    label at ``t + 1``. Positions labelled ``-100`` are dropped. Without
    labels, padding positions are dropped using ``attention_mask``.
    """
    logits = logits.detach().float()
    if logits.dim() == 3:
        if labels is not None and torch.is_tensor(labels) and labels.dim() == 2:
            flat = logits[:, :-1, :].reshape(-1, logits.size(-1))
            lab = labels[:, 1:].reshape(-1).to(flat.device)
            keep = lab != -100
            return flat[keep], lab[keep]
        flat = logits.reshape(-1, logits.size(-1))
        if attention_mask is not None and torch.is_tensor(attention_mask) \
                and attention_mask.shape == logits.shape[:2]:
            flat = flat[attention_mask.reshape(-1).to(flat.device) != 0]
        return flat, None
    flat = logits.reshape(-1, logits.size(-1))
    if labels is None or not torch.is_tensor(labels) or labels.numel() != flat.size(0) \
            or labels.is_floating_point():
        return flat, None
    lab = labels.reshape(-1).to(flat.device)
    keep = lab != -100
    return flat[keep], lab[keep]


class LogitMetrics(MetricModule):
    """Output-head confidence, entropy and margin per training step."""

    STEP_KEYS = ("logit_confidence_mean", "logit_entropy", "logit_margin_mean")

    def __init__(self, inspector: ModelInspector, config: Optional[ExtractionConfig] = None):
        super().__init__(inspector)

    def collect(
        self,
        *,
        outputs: Any = None,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, float]:
        if outputs is None:
            return {}
        logits = _extract_logits(outputs)
        if not torch.is_tensor(logits) or logits.dim() < 2 or logits.size(-1) < 2:
            return {}
        with torch.no_grad():
            flat, lab = flatten_predictions(logits, labels, attention_mask)
            if flat.size(0) == 0:
                return {}
            probs = torch.softmax(flat, dim=-1)
            metrics = {
                "logit_confidence_mean": float(probs.max(dim=-1).values.mean().item()),
                "logit_entropy": float(
                    -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).mean().item()),
            }
            if lab is not None and lab.numel() > 0 and int(lab.max()) < flat.size(-1) \
                    and int(lab.min()) >= 0:
                true = flat.gather(1, lab.view(-1, 1)).squeeze(1)
                other = flat.clone()
                other.scatter_(1, lab.view(-1, 1), float("-inf"))
                metrics["logit_margin_mean"] = float(
                    (true - other.max(dim=-1).values).mean().item())
        return metrics


class CalibrationAccumulator:
    """Streaming expected calibration error over one validation pass.

    ``ECE = sum_b (n_b / n) * |accuracy_b - confidence_b|`` with
    ``num_bins`` equal-width confidence bins on [0, 1].
    """

    def __init__(self, num_bins: int = 15) -> None:
        self.num_bins = int(num_bins)
        self.reset()

    def reset(self) -> None:
        self.count = torch.zeros(self.num_bins, dtype=torch.float64)
        self.conf_sum = torch.zeros(self.num_bins, dtype=torch.float64)
        self.correct_sum = torch.zeros(self.num_bins, dtype=torch.float64)

    def update(self, logits: torch.Tensor, labels: torch.Tensor,
               attention_mask: Optional[torch.Tensor] = None) -> None:
        with torch.no_grad():
            flat, lab = flatten_predictions(logits, labels, attention_mask)
            if lab is None or lab.numel() == 0:
                return
            probs = torch.softmax(flat, dim=-1)
            conf, pred = probs.max(dim=-1)
            correct = (pred == lab).double().cpu()
            conf = conf.double().cpu()
            bins = torch.clamp((conf * self.num_bins).ceil().long() - 1, 0, self.num_bins - 1)
            self.count.index_add_(0, bins, torch.ones_like(conf))
            self.conf_sum.index_add_(0, bins, conf)
            self.correct_sum.index_add_(0, bins, correct)

    @property
    def total(self) -> float:
        return float(self.count.sum().item())

    def value(self) -> Optional[float]:
        n = self.count.sum()
        if n <= 0:
            return None
        used = self.count > 0
        gap = (self.correct_sum[used] - self.conf_sum[used]).abs()
        return float((gap.sum() / n).item())
