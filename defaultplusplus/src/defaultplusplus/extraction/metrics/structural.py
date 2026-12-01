"""StructuralMetrics: FFN, LayerNorm, residual, representation and embedding metrics.

Layer-internal metrics are measured on every layer at every training
step from the tensors recorded by :class:`SublayerCapture`, and are
emitted as ``L{layer}_{metric}``:

  ffn_out_norm     mean L2 norm of the FFN sublayer output per token
  ln_gamma_norm    L2 norm of the LayerNorm scale parameter, averaged
                   over the normalization modules of the layer
  ln_post_std      post-norm distribution: standard deviation of each
                   hidden unit of the layer's last LayerNorm output across
                   tokens, averaged over hidden units
  res_cos_sim      cosine similarity between the residual stream entering
                   and leaving the layer, averaged over tokens
  cka_layer_sim    linear CKA (Kornblith et al., 2019) between the
                   residual stream entering and leaving the layer

Behavioral embedding metrics, emitted without a layer prefix:

  embedding_norm_mean  mean L2 norm of the input token embeddings
  embedding_token_var  token-level variance: variance of the input token
                       embeddings across tokens, averaged over hidden units

Token statistics use the non-padding positions of the batch, capped at
``ffn_probe_tokens`` tokens (``representation_tokens`` for CKA). A metric
is left out of a step when its tensors were not recorded.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from .base import MetricModule, _valid_tokens
from ..inspector import ModelInspector
from ...config import ExtractionConfig


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Linear centered kernel alignment between two ``(n, d)`` representations."""
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    kx = x @ x.T
    ky = y @ y.T
    hsic = (kx * ky).sum()
    norm = kx.norm() * ky.norm()
    if norm <= 0:
        return float("nan")
    return float((hsic / norm).item())


class StructuralMetrics(MetricModule):
    """FFN, LayerNorm, residual, CKA and embedding metrics."""

    LAYER_KEYS = ("ffn_out_norm", "ln_gamma_norm", "ln_post_std",
                  "res_cos_sim", "cka_layer_sim")
    STEP_KEYS = ("embedding_norm_mean", "embedding_token_var")

    def __init__(self, inspector: ModelInspector, config: Optional[ExtractionConfig] = None):
        super().__init__(inspector)
        cfg = config or ExtractionConfig()
        self.ffn_probe_tokens = cfg.ffn_probe_tokens
        self.representation_tokens = cfg.representation_tokens

    @property
    def requires_hidden_states(self) -> bool:
        return True

    def collect(
        self,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        sublayer_capture: Any = None,
        **kwargs,
    ) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        cap = sublayer_capture if (sublayer_capture is not None
                                   and getattr(sublayer_capture, "installed", False)) else None
        n_layers = self.inspector.num_layers or 0

        with torch.no_grad():
            for i in range(n_layers):
                values = self._layer_metrics(i, cap, attention_mask)
                for key, value in values.items():
                    if math.isfinite(value):
                        metrics[f"L{i}_{key}"] = value
            metrics.update(self._embedding_metrics(input_ids, attention_mask))
        return metrics

    def _layer_metrics(self, i: int, cap: Any,
                       attention_mask: Optional[torch.Tensor]) -> Dict[str, float]:
        out: Dict[str, float] = {}

        gammas = [m.weight.detach().float().norm().item()
                  for m in self.inspector.get_layernorm_modules(i)
                  if torch.is_tensor(getattr(m, "weight", None))]
        if gammas:
            out["ln_gamma_norm"] = float(sum(gammas) / len(gammas))

        if cap is None:
            return out

        ffn_out = _valid_tokens(cap.get(i, "ffn_out"), attention_mask, self.ffn_probe_tokens)
        if ffn_out is not None:
            out["ffn_out_norm"] = float(ffn_out.norm(dim=-1).mean().item())

        ln_out = None
        for ord_idx in range(8):
            tap = cap.get(i, f"ln{ord_idx}_out")
            if tap is not None:
                ln_out = tap
        ln_rows = _valid_tokens(ln_out, attention_mask, self.ffn_probe_tokens)
        if ln_rows is not None and ln_rows.size(0) > 1:
            out["ln_post_std"] = float(ln_rows.std(dim=0, unbiased=False).mean().item())

        h_in = cap.get(i, "layer_in")
        h_out = cap.get(i, "layer_out")
        if (torch.is_tensor(h_in) and torch.is_tensor(h_out)
                and h_in.shape == h_out.shape):
            x = _valid_tokens(h_in, attention_mask, self.representation_tokens)
            y = _valid_tokens(h_out, attention_mask, self.representation_tokens)
            if x is not None and y is not None:
                cos = F.cosine_similarity(x, y, dim=-1).clamp(-1.0, 1.0)
                out["res_cos_sim"] = float(cos.mean().item())
                if x.size(0) > 1:
                    out["cka_layer_sim"] = linear_cka(x, y)
        return out

    def _embedding_metrics(self, input_ids: Optional[torch.Tensor],
                           attention_mask: Optional[torch.Tensor]) -> Dict[str, float]:
        embedding = self.inspector.embedding
        if embedding is None or input_ids is None or not torch.is_tensor(input_ids) \
                or input_ids.dim() != 2:
            return {}
        try:
            device = next(embedding.parameters()).device
        except StopIteration:
            return {}
        embeds = embedding(input_ids.to(device))
        if not torch.is_tensor(embeds):
            return {}
        rows = _valid_tokens(embeds, attention_mask)
        if rows is None:
            return {}
        out = {"embedding_norm_mean": float(rows.norm(dim=-1).mean().item())}
        if rows.size(0) > 1:
            out["embedding_token_var"] = float(rows.var(dim=0, unbiased=False).mean().item())
        return out
