"""MetricModule abstract base class and shared utilities.

Every module returns a dictionary of per-step measurements. A module
leaves a key out when the quantity cannot be measured on that step (for
example, no attention weights were returned). The aggregation step then
treats the value as missing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import torch

from ..inspector import ModelInspector


class MetricModule(ABC):
    """Abstract base for all metric collection modules."""

    def __init__(self, inspector: ModelInspector):
        self.inspector = inspector

    @property
    def requires_attention_weights(self) -> bool:
        return False

    @property
    def requires_hidden_states(self) -> bool:
        return False

    @abstractmethod
    def collect(
        self,
        *,
        loss: Any = None,
        model: Optional[torch.nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        outputs: Any = None,
        labels: Optional[torch.Tensor] = None,
        attention_weights: Any = None,
        hidden_states: Any = None,
        attention_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        batch_idx: int = 0,
        epoch: int = 0,
        step_time: Optional[float] = None,
    ) -> Dict[str, float]:
        ...


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def _extract_logits(outputs: Any) -> torch.Tensor:
    """Return logits tensor from HF output variants."""
    if hasattr(outputs, 'logits'):
        return outputs.logits
    if isinstance(outputs, (list, tuple)):
        return outputs[0]
    return outputs


def _token_mask(tensor: torch.Tensor,
                attention_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Return a boolean ``(batch, seq)`` mask of non-padding positions of ``tensor``.

    ``tensor`` has shape ``(batch, seq, ...)``. Returns ``None`` when the
    mask does not cover the tensor's leading dimensions.
    """
    if attention_mask is None or not torch.is_tensor(attention_mask):
        return torch.ones(tensor.shape[:2], dtype=torch.bool, device=tensor.device)
    if attention_mask.dim() != 2:
        return None
    b, s = tensor.shape[:2]
    if attention_mask.size(0) < b or attention_mask.size(1) < s:
        return None
    return attention_mask[:b, :s].to(tensor.device) != 0


def _valid_tokens(tensor: Optional[torch.Tensor],
                  attention_mask: Optional[torch.Tensor],
                  max_tokens: Optional[int] = None) -> Optional[torch.Tensor]:
    """Return the ``(n_tokens, hidden)`` rows of ``tensor`` at non-padding positions."""
    if tensor is None or not torch.is_tensor(tensor) or tensor.dim() != 3:
        return None
    mask = _token_mask(tensor, attention_mask)
    if mask is None:
        return None
    rows = tensor.detach().float()[mask]
    if max_tokens is not None and rows.size(0) > max_tokens:
        rows = rows[:max_tokens]
    return rows if rows.size(0) > 0 else None
