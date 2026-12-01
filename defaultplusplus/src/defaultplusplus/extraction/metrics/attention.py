"""AttentionMetrics: the attention, score and QKV-alignment metrics of the feature schema.

Every metric is measured on every layer at every training step and is
emitted as ``L{layer}_{metric}``. Per-query quantities are averaged over
the batch, the heads and the non-padding query positions.

Attention group:
  attention_entropy             -sum_k a_qk log a_qk
  attention_mass_pad            attention mass on padding keys
  head_similarity_mean          mean pairwise cosine similarity between the
                                heads' batch-averaged attention maps
  attention_head_util           head usage: exp(H(p)) / n_heads, where p_h is
                                head h's share of the mean output norm
                                ||a_h V_h|| over non-padding queries
  attention_weight_eff_rank     attention rank: effective rank
                                exp(H(sigma / sum sigma)) of each head's
                                attention matrix over non-padding tokens
  attention_cross_example_leak  fraction of queries whose mass on keys
                                that are padding in their own example but
                                active in another example exceeds
                                ``attention_leak_threshold``
  attention_mass_future         attention mass on keys after the query
Score group:
  pre_softmax_score_mean        mean of Q K^T / sqrt(d_head) over
                                non-padding query and key pairs
QKV alignment group:
  qkv_alignment_{qk,qv,kv}_cos_mean
                                cosine similarity between the per-head
                                query, key and value vectors of each token

Q, K and V come from the projection outputs recorded by
:class:`SublayerCapture`. Metrics that need them are left out of a step
when they were not recorded.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from .base import MetricModule
from ..inspector import ModelInspector
from ...config import ExtractionConfig


class AttentionMetrics(MetricModule):
    """Attention-distribution, score and QKV-alignment metrics on every layer."""

    LAYER_KEYS = (
        "attention_entropy",
        "attention_mass_pad",
        "head_similarity_mean",
        "attention_head_util",
        "attention_weight_eff_rank",
        "attention_cross_example_leak",
        "attention_mass_future",
        "pre_softmax_score_mean",
        "qkv_alignment_qk_cos_mean",
        "qkv_alignment_qv_cos_mean",
        "qkv_alignment_kv_cos_mean",
    )

    def __init__(self, inspector: ModelInspector, config: Optional[ExtractionConfig] = None):
        super().__init__(inspector)
        cfg = config or ExtractionConfig()
        self.attention_leak_threshold = cfg.attention_leak_threshold
        self.rank_max_examples = max(1, int(cfg.attention_rank_max_examples))

    @property
    def requires_attention_weights(self) -> bool:
        return True

    def collect(
        self,
        *,
        attention_weights: Any = None,
        attention_mask: Optional[torch.Tensor] = None,
        sublayer_capture: Any = None,
        **kwargs,
    ) -> Dict[str, float]:
        if attention_weights is None:
            return {}
        attentions = (list(attention_weights)
                      if isinstance(attention_weights, (list, tuple))
                      else [attention_weights])
        metrics: Dict[str, float] = {}
        with torch.no_grad():
            for layer_idx in self.inspector.get_sampled_layer_indices():
                if layer_idx >= len(attentions) or not torch.is_tensor(attentions[layer_idx]):
                    continue
                attn = attentions[layer_idx]
                if attn.dim() != 4:
                    continue
                values = self._layer_metrics(attn.detach().float(), layer_idx,
                                             attention_mask, sublayer_capture)
                for key, value in values.items():
                    if math.isfinite(value):
                        metrics[f"L{layer_idx}_{key}"] = value
        return metrics

    # ── One layer ────────────────────────────────────────────────────────
    def _layer_metrics(self, attn: torch.Tensor, layer_idx: int,
                       attention_mask: Optional[torch.Tensor],
                       capture: Any) -> Dict[str, float]:
        b, h, sq, sk = attn.shape
        key_valid = self._key_valid(attention_mask, b, sk, attn.device)
        query_valid = key_valid[:, sk - sq:] if sq <= sk else torch.ones(
            b, sq, dtype=torch.bool, device=attn.device)
        qw = query_valid.float()[:, None, :].expand(b, h, sq)
        denom = qw.sum().clamp_min(1.0)

        def qmean(x: torch.Tensor) -> float:
            return float((x * qw).sum().item() / denom.item())

        out: Dict[str, float] = {}
        probs = attn.clamp_min(1e-12)
        out["attention_entropy"] = qmean(-(attn * probs.log()).sum(dim=-1))

        pad_keys = (~key_valid).float()[:, None, None, :]
        out["attention_mass_pad"] = qmean((attn * pad_keys).sum(dim=-1))

        global_active = key_valid.any(dim=0, keepdim=True)
        cross = ((~key_valid) & global_active).float()[:, None, None, :]
        cross_mass = (attn * cross).sum(dim=-1)
        out["attention_cross_example_leak"] = qmean(
            (cross_mass > self.attention_leak_threshold).float())

        future = torch.triu(torch.ones(sq, sk, device=attn.device), diagonal=1 + sk - sq)
        out["attention_mass_future"] = qmean((attn * future).sum(dim=-1))

        out["head_similarity_mean"] = self._head_similarity(attn)
        out["attention_weight_eff_rank"] = self._effective_rank(attn, key_valid, sq, sk)

        q = k = v = None
        if capture is not None and getattr(capture, "installed", False):
            q = self._reshape_to_heads(capture.get(layer_idx, "q"))
            head_dim = q.size(-1) if q is not None else None
            k = self._reshape_to_heads(capture.get(layer_idx, "k"), head_dim=head_dim)
            v = self._reshape_to_heads(capture.get(layer_idx, "v"), head_dim=head_dim)

        if v is not None and v.shape[:3] == (b, h, sk):
            out["attention_head_util"] = self._head_usage(attn, v, qw)

        if q is not None and k is not None and q.size(2) == sq and k.size(2) == sk \
                and q.size(0) == b and k.size(0) == b:
            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(max(q.size(-1), 1))
            pair = (query_valid[:, None, :, None] & key_valid[:, None, None, :]).expand_as(scores)
            if pair.any():
                out["pre_softmax_score_mean"] = float(scores[pair].mean().item())

        if q is not None and k is not None and v is not None \
                and q.shape == k.shape == v.shape and q.shape[:3] == (b, h, sq):
            for name, a, c in (("qk", q, k), ("qv", q, v), ("kv", k, v)):
                cos = F.cosine_similarity(a, c, dim=-1).clamp(-1.0, 1.0)
                out[f"qkv_alignment_{name}_cos_mean"] = qmean(cos)
        return out

    @staticmethod
    def _key_valid(attention_mask: Optional[torch.Tensor], b: int, sk: int,
                   device: torch.device) -> torch.Tensor:
        if (attention_mask is not None and torch.is_tensor(attention_mask)
                and attention_mask.dim() == 2 and attention_mask.size(0) >= b
                and attention_mask.size(1) == sk):
            return attention_mask[:b].to(device) != 0
        return torch.ones(b, sk, dtype=torch.bool, device=device)

    @staticmethod
    def _head_similarity(attn: torch.Tensor) -> float:
        b, h = attn.shape[:2]
        if h < 2:
            return float("nan")
        patterns = attn.reshape(b, h, -1).mean(dim=0)
        normed = F.normalize(patterns, dim=-1)
        sims = normed @ normed.T
        iu = torch.triu_indices(h, h, offset=1)
        return float(sims[iu[0], iu[1]].mean().item())

    def _effective_rank(self, attn: torch.Tensor, key_valid: torch.Tensor,
                        sq: int, sk: int) -> float:
        if sq != sk:
            return float("nan")
        ranks = []
        for row in range(min(attn.size(0), self.rank_max_examples)):
            idx = key_valid[row].nonzero(as_tuple=False).view(-1)
            if idx.numel() == 0:
                continue
            mat = attn[row][:, idx][:, :, idx]
            sv = torch.linalg.svdvals(mat)
            total = sv.sum(dim=-1, keepdim=True)
            p = sv / total.clamp_min(1e-12)
            ent = -(p * p.clamp_min(1e-12).log()).sum(dim=-1)
            ranks.append(ent.exp())
        if not ranks:
            return float("nan")
        return float(torch.cat(ranks).mean().item())

    @staticmethod
    def _head_usage(attn: torch.Tensor, v: torch.Tensor, qw: torch.Tensor) -> float:
        head_out = torch.matmul(attn, v)
        norms = head_out.norm(dim=-1)
        per_head = (norms * qw).sum(dim=(0, 2)) / qw[:, 0, :].sum().clamp_min(1.0)
        total = per_head.sum()
        if total <= 0:
            return 0.0
        p = per_head / total
        ent = -(p * p.clamp_min(1e-12).log()).sum()
        return float(ent.exp().item() / attn.size(1))

    def _reshape_to_heads(
        self, tensor: Optional[torch.Tensor], head_dim: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Return ``tensor`` reshaped to ``(batch, heads, seq, head_dim)``.

        Accepts a projection output of shape ``(batch, seq, width)`` or an
        already-shaped ``(batch, heads, seq, head_dim)`` tensor.

        Pass ``head_dim`` (taken from the query) when reshaping keys and
        values. Grouped-query attention (Llama 3, Mistral, Qwen2) gives K
        and V fewer heads than Q, so their width is ``n_kv_heads * head_dim``.
        Those heads are repeated to the query head count, the same way
        the attention computation shares them.
        """
        if tensor is None or not torch.is_tensor(tensor):
            return None
        n_heads = self.inspector.num_heads or 1
        if tensor.dim() == 4:
            return tensor.detach().float()
        if tensor.dim() != 3:
            return None
        batch_size, seq_len, width = tensor.shape
        if head_dim is None:
            if width % n_heads != 0:
                return None
            head_dim = width // n_heads
        if head_dim <= 0 or width % head_dim != 0:
            return None
        n_tensor_heads = width // head_dim
        out = tensor.detach().float().reshape(
            batch_size, seq_len, n_tensor_heads, head_dim).transpose(1, 2)
        if n_tensor_heads != n_heads:
            if n_tensor_heads > n_heads or n_heads % n_tensor_heads != 0:
                return None
            out = out.repeat_interleave(n_heads // n_tensor_heads, dim=1)
        return out
