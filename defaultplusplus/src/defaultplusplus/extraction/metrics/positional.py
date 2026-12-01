"""PositionalMetrics: positional sensitivity per training step.

``positional_sensitivity`` measures how much the model's output depends
on token positions. Two no-grad forwards run in eval mode on the first
``positional_probe_batch_size`` rows of the step's batch, cut to
``positional_probe_max_seq_len`` tokens: one with the original positions
and one where the sequence positions are randomly permuted while the
tokens stay in place. The metric is the mean symmetric KL divergence
between the two output distributions (per example for sequence
classification, per non-padding token for causal LMs).

Positions are permuted on the output of the learned absolute position
embedding when the model has one, and otherwise through the
``position_ids`` argument. The metric is left out when neither exists.
The permutation uses a generator seeded from the step index, so the
global random state of the training run is untouched.
"""

from __future__ import annotations

import inspect as _inspect
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from .base import MetricModule, _extract_logits
from ..inspector import ModelInspector
from ...config import ExtractionConfig


def symmetric_kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """Per-row symmetric KL divergence between softmax(p) and softmax(q)."""
    p = F.log_softmax(p_logits.detach().double(), dim=-1)
    q = F.log_softmax(q_logits.detach().double(), dim=-1)
    pq = (p.exp() * (p - q)).sum(dim=-1)
    qp = (q.exp() * (q - p)).sum(dim=-1)
    return (pq + qp).clamp_min(0.0)


class PositionalMetrics(MetricModule):
    """Output sensitivity to a permutation of token positions."""

    STEP_KEYS = ("positional_sensitivity",)

    def __init__(self, inspector: ModelInspector, config: Optional[ExtractionConfig] = None):
        super().__init__(inspector)
        cfg = config or ExtractionConfig()
        self.rows = max(1, int(cfg.positional_probe_batch_size))
        self.cols = max(2, int(cfg.positional_probe_max_seq_len))
        self.seed = int(cfg.positional_probe_seed)

    def collect(
        self,
        *,
        model: Optional[torch.nn.Module] = None,
        attention_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        batch_idx: int = 0,
        sublayer_capture: Any = None,
        **kwargs,
    ) -> Dict[str, float]:
        if model is None or input_ids is None or not torch.is_tensor(input_ids) \
                or input_ids.dim() != 2 or input_ids.size(1) < 2:
            return {}
        ids = input_ids[: self.rows, : self.cols]
        mask = (attention_mask[: self.rows, : self.cols]
                if torch.is_tensor(attention_mask) and attention_mask.dim() == 2 else None)
        gen = torch.Generator().manual_seed(self.seed + int(batch_idx))
        perm = torch.randperm(ids.size(1), generator=gen)

        suspend = (sublayer_capture.suspended()
                   if sublayer_capture is not None and hasattr(sublayer_capture, "suspended")
                   else _null())
        was_training = model.training
        try:
            model.eval()
            with torch.no_grad(), suspend:
                kwargs_ = {"input_ids": ids}
                if mask is not None:
                    kwargs_["attention_mask"] = mask
                base = _extract_logits(model(**kwargs_))
                permuted = self._permuted_forward(model, kwargs_, perm.to(ids.device))
        except Exception:
            return {}
        finally:
            model.train(was_training)
        if permuted is None or not torch.is_tensor(base) or base.shape != permuted.shape:
            return {}

        div = symmetric_kl(base, permuted)
        if div.dim() == 2 and mask is not None:
            keep = mask.to(div.device) != 0
            div = div[keep]
        if div.numel() == 0:
            return {}
        return {"positional_sensitivity": float(div.mean().item())}

    def _permuted_forward(self, model: torch.nn.Module, kwargs_: dict,
                          perm: torch.Tensor) -> Optional[torch.Tensor]:
        pos_emb = self.inspector.get_position_embedding()
        if pos_emb is not None:
            def _hook(_m, _inp, out):
                if torch.is_tensor(out) and out.dim() >= 2 and out.size(-2) == perm.numel():
                    return out.index_select(-2, perm.to(out.device))
                return out
            handle = pos_emb.register_forward_hook(_hook)
            try:
                return _extract_logits(model(**kwargs_))
            finally:
                handle.remove()
        try:
            params = _inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            return None
        if "position_ids" not in params:
            return None
        ids = kwargs_["input_ids"]
        position_ids = perm.view(1, -1).expand(ids.size(0), -1).to(ids.device)
        return _extract_logits(model(**kwargs_, position_ids=position_ids))


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
