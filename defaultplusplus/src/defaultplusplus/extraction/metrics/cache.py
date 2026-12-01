"""CacheMetrics: the decoder KV-cache metrics of the feature schema.

Both metrics compare a fresh forward with a cached forward at sampled
positions ``t`` in the second half of the sequence. The fresh forward
runs on tokens ``[0..t]``. The cached forward builds a KV cache on
``[0..t-1]`` and then runs the single token ``t`` against that cache.

  cache_hidden_similarity  cosine similarity between the final-layer
                           hidden state at ``t`` from the two forwards
  cache_kl_divergence      symmetric KL divergence between the next-token
                           distributions at ``t`` from the two forwards

On a correct model the two forwards agree within numerical precision
(similarity 1, divergence 0). Faults in the cache path move both.
The probe runs every ``cache_probe_interval`` steps on the first
``cache_probe_batch_size`` rows of the batch.
"""

from __future__ import annotations

import inspect as _inspect
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from ..._cache_compat import cache_kwarg_name, output_cache

from .base import MetricModule
from ..inspector import ModelInspector
from ...config import ExtractionConfig


class CacheMetrics(MetricModule):
    """KV-cache hidden similarity and distribution divergence (decoder only)."""

    STEP_KEYS = ("cache_hidden_similarity", "cache_kl_divergence")

    def __init__(self, inspector: ModelInspector,
                 config: Optional[ExtractionConfig] = None):
        super().__init__(inspector)
        cfg = config or ExtractionConfig()
        self.cache_probe_interval = max(1, int(cfg.cache_probe_interval))
        self.cache_probe_positions = max(1, int(cfg.cache_probe_positions))
        self.cache_probe_max_seq_len = max(4, int(cfg.cache_probe_max_seq_len))
        self.cache_probe_batch_size = max(1, int(cfg.cache_probe_batch_size))

    def collect(
        self,
        *,
        model: Optional[torch.nn.Module] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        batch_idx: int = 0,
        sublayer_capture: Any = None,
        **kwargs,
    ) -> Dict[str, float]:
        if model is None or input_ids is None:
            return {}
        if batch_idx % self.cache_probe_interval != 0:
            return {}
        rows = self.cache_probe_batch_size
        ids = input_ids[:rows] if torch.is_tensor(input_ids) else input_ids
        mask = attention_mask[:rows] if torch.is_tensor(attention_mask) else None
        suspend = (sublayer_capture.suspended()
                   if sublayer_capture is not None and hasattr(sublayer_capture, "suspended")
                   else None)
        if suspend is not None:
            with suspend:
                result = self._cache_probe(model=model, input_ids=ids, attention_mask=mask)
        else:
            result = self._cache_probe(model=model, input_ids=ids, attention_mask=mask)
        if result is None:
            return {}
        kl, sim = result
        out = {"cache_kl_divergence": float(kl)}
        if sim is not None:
            out["cache_hidden_similarity"] = float(sim)
        return out

    def _compute_cache_nll_divergence(
        self,
        *,
        model: torch.nn.Module,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> Optional[float]:
        """Return ``cache_kl_divergence`` for one batch, or ``None`` if the probe cannot run."""
        result = self._cache_probe(model=model, input_ids=input_ids,
                                   attention_mask=attention_mask)
        return None if result is None else result[0]

    def _cache_probe(
        self,
        *,
        model: torch.nn.Module,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> Optional[Tuple[float, Optional[float]]]:
        """Return ``(cache_kl_divergence, cache_hidden_similarity)`` averaged over positions."""
        if not torch.is_tensor(input_ids) or input_ids.dim() != 2:
            return None
        seq_len = int(input_ids.size(1))
        if seq_len < 4:
            return None
        seq_len = min(seq_len, self.cache_probe_max_seq_len)

        sig_params = _safe_sig_params(model)
        # A forward that exposes only ``**kwargs`` (for example a fault
        # injector wrapper) is assumed to accept the cache arguments.
        if sig_params is not None and not _accepts_var_keyword(sig_params):
            if (("past_key_values" not in sig_params and "cache" not in sig_params)
                    or "use_cache" not in sig_params):
                return None

        positions = self._sample_probe_positions(seq_len)
        if not positions:
            return None

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                kls: List[float] = []
                sims: List[float] = []
                for t in positions:
                    res = self._probe_position(
                        model=model,
                        input_ids=input_ids[:, :seq_len],
                        attention_mask=(
                            attention_mask[:, :seq_len]
                            if attention_mask is not None else None
                        ),
                        position=t,
                        sig_params=sig_params,
                    )
                    if res is None:
                        continue
                    kls.append(res[0])
                    if res[1] is not None:
                        sims.append(res[1])
        except Exception:
            return None
        finally:
            model.train(was_training)

        if not kls:
            return None
        sim = float(sum(sims) / len(sims)) if sims else None
        return float(sum(kls) / len(kls)), sim

    def _sample_probe_positions(self, seq_len: int) -> List[int]:
        """Sample ``cache_probe_positions`` indices in the second half
        of the sequence so the cache has meaningful context.
        """
        start = max(2, seq_len // 2)
        end = seq_len  # exclusive
        if end - start < 1:
            return []
        n = min(self.cache_probe_positions, end - start)
        if n <= 0:
            return []
        if n == 1:
            return [end - 1]
        # Evenly spaced positions in [start, end-1].
        step = max(1, (end - 1 - start) // (n - 1))
        return [min(end - 1, start + i * step) for i in range(n)]

    def _probe_position(
        self,
        *,
        model: torch.nn.Module,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position: int,
        sig_params: Optional[Any],
    ) -> Optional[Tuple[float, Optional[float]]]:
        if position <= 0 or position >= input_ids.size(1):
            return None

        prefix_ids = input_ids[:, :position]
        token_ids = input_ids[:, position:position + 1]

        prefix_mask = attention_mask[:, :position] if attention_mask is not None else None
        full_mask = attention_mask[:, :position + 1] if attention_mask is not None else None

        accepts_var = _accepts_var_keyword(sig_params) if sig_params is not None else False
        accepts_mask = sig_params is None or accepts_var or "attention_mask" in sig_params
        accepts_position_ids = (
            sig_params is None or accepts_var or "position_ids" in sig_params
        )

        # Fresh forward over [0..t]. Read logits at position t.
        fresh_kwargs = {"input_ids": input_ids[:, :position + 1],
                        "output_hidden_states": True}
        if full_mask is not None and accepts_mask:
            fresh_kwargs["attention_mask"] = full_mask
        fresh_out = model(**fresh_kwargs)
        fresh_logits = _extract_logits(fresh_out)
        if fresh_logits is None or fresh_logits.dim() < 2:
            return None
        fresh_t = fresh_logits[:, position, :]

        # Cached forward. Build the cache on [0..t-1], then run [t].
        warm_kwargs = {"input_ids": prefix_ids, "use_cache": True}
        if prefix_mask is not None and accepts_mask:
            warm_kwargs["attention_mask"] = prefix_mask
        warm_out = model(**warm_kwargs)
        past_kv = output_cache(warm_out)
        if past_kv is None:
            return None

        cached_kwargs = {
            "input_ids": token_ids,
            cache_kwarg_name(model): past_kv,
            "use_cache": True,
            "output_hidden_states": True,
        }
        if full_mask is not None and accepts_mask:
            # HF expects an attention_mask covering the full cached length
            # plus the new token when past_key_values is provided.
            cached_kwargs["attention_mask"] = full_mask
        if accepts_position_ids:
            cached_kwargs["position_ids"] = torch.full_like(token_ids, position)
        try:
            cached_out = model(**cached_kwargs)
        except TypeError:
            cached_kwargs.pop("position_ids", None)
            cached_out = model(**cached_kwargs)
        cached_logits = _extract_logits(cached_out)
        if cached_logits is None or cached_logits.dim() < 2:
            return None
        cached_t = cached_logits[:, -1, :]

        if fresh_t.shape != cached_t.shape:
            return None

        sim = None
        fresh_h = _last_hidden(fresh_out)
        cached_h = _last_hidden(cached_out)
        if fresh_h is not None and cached_h is not None:
            a = fresh_h[:, position, :].double()
            b = cached_h[:, -1, :].double()
            if a.shape == b.shape:
                sim = float(F.cosine_similarity(a, b, dim=-1).clamp(-1.0, 1.0).mean().item())
        return _symmetric_kl(fresh_t, cached_t), sim


def _safe_sig_params(model: torch.nn.Module) -> Optional[Any]:
    """Return ``model.forward``'s parameter mapping, or ``None`` on failure."""
    try:
        return _inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return None


def _accepts_var_keyword(params: Any) -> bool:
    """Return True iff ``params`` contains a ``**kwargs`` parameter."""
    try:
        return any(p.kind == _inspect.Parameter.VAR_KEYWORD
                   for p in params.values())
    except Exception:
        return False


def _extract_logits(output: Any) -> Optional[torch.Tensor]:
    """Pull the logits tensor out of an HF model output."""
    logits = getattr(output, "logits", None)
    if isinstance(logits, torch.Tensor):
        return logits
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    return None


def _last_hidden(output: Any) -> Optional[torch.Tensor]:
    """Return the final-layer hidden states from an HF output, if present."""
    hs = getattr(output, "hidden_states", None)
    if isinstance(hs, (tuple, list)) and hs and torch.is_tensor(hs[-1]):
        return hs[-1]
    return None


def _symmetric_kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    """Return the mean symmetric KL divergence between softmax(p) and softmax(q).

    Computed in double precision. Returns NaN when the logits are not finite.
    """
    p = F.log_softmax(p_logits.detach().to(torch.float64), dim=-1)
    q = F.log_softmax(q_logits.detach().to(torch.float64), dim=-1)
    pq = (p.exp() * (p - q)).sum(dim=-1).clamp_min(0.0)
    qp = (q.exp() * (q - p)).sum(dim=-1).clamp_min(0.0)
    div = float((pq + qp).mean().item())
    return div if div == div and div != float("inf") else float("nan")
