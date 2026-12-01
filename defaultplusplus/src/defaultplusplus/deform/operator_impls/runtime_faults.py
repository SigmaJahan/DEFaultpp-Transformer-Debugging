"""Injectors for operators that act on attention settings, masks, scores,
positions, residual paths, gradients and dropout rather than on stored
weights.

Each class backs up what it changes in ``_apply`` and restores it in
``_undo``, so the model leaves the context manager unchanged. Every class
raises ``ValueError`` when the model has no module the operator can act
on, so the runner discards the configuration as not applicable.

Operators implemented here:

  SDS  attention score scaling set to 1 (drops 1/sqrt(d_k))
  KMD  configuration states dropout ``p_cfg`` while the attention kernel
       applies ``p_kern``
  KSB  attention backend switched from an optimized kernel to eager
  KMC  attention backend switched to a reduced-memory chunked kernel
  KFT  attention inputs sent through bfloat16 (``dtype``) or a
       non-contiguous layout (``layout``)
  KRP  attention-kernel matrix products run in tf32, fp16 or bf16
  QHD  per-head size changed so the same weights split into a different
       (heads, head_dim) factorization
  QSW  outputs of the query and key projections swapped
  MCB  a fraction of future keys made visible in a causal decoder
  VEC  a causal mask applied inside an encoder
  SPD  dropout applied to the pre-softmax score tensor
  SUC  pre-softmax score tensor cast to fp16
  VSH  every head except the first masked after softmax
  POE  positional contribution zeroed
  PSI  position ids shifted by ``delta``
  PTL  position ids clamped below ``cutoff``
  RRS  skip connection of each sublayer removed
  RSR  skip connection of each sublayer scaled by ``factor``
  RIN  Gaussian noise with standard deviation ``sigma`` added to the
       skip connection of each sublayer
  FRG  L2 coefficient ``scheme`` applied to FFN weight gradients
  NWD  L2 coefficient ``coefficient`` applied to norm-layer parameters
  RGC  max-norm gradient clipping threshold replaced by ``value``
  RDR  residual-branch dropout set to ``p``

Layers are 1-based. A configuration names blocks
``1..L`` and :func:`matches_layer` maps block ``l`` to the HuggingFace
block index ``l - 1``.
"""
from __future__ import annotations

import inspect
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..injection import FaultInjector

# ── Layer selection ──────────────────────────────────────────────────────
# Names of the ModuleList that holds the transformer blocks in the
# supported HuggingFace families (``encoder.layer``, ``transformer.layer``,
# ``transformer.h``, ``model.layers``).
_BLOCK_CONTAINERS = ("layer", "layers", "h", "block", "blocks")


def block_index(name: str) -> int | None:
    """Return the 0-based HuggingFace block index in a dotted name.

    The index is the integer that directly follows a block container
    (``encoder.layer.3.attention`` gives 3). Names outside the block
    stack, such as embeddings or the output head, return ``None``.
    """
    tokens = name.split(".")
    for i, tok in enumerate(tokens[:-1]):
        if tok.lower() in _BLOCK_CONTAINERS and tokens[i + 1].isdigit():
            return int(tokens[i + 1])
    return None


def matches_layer(name: str, layers: tuple[int, ...] | list[int]) -> bool:
    """Return True when ``name`` lies in one of the 1-indexed ``layers``.

    An empty ``layers`` selects every name. Layer ``l`` maps to the
    HuggingFace block index ``l - 1``. Names outside the block stack
    never match a non-empty layer set.
    """
    if not layers:
        return True
    wanted = {int(i) - 1 for i in layers}
    idx = block_index(name)
    return idx is not None and idx in wanted


def transformer_blocks(model: nn.Module,
                       layers: tuple[int, ...] = ()) -> list[tuple[str, nn.Module]]:
    """Return ``(name, block)`` for the selected transformer blocks."""
    wanted = {int(x) for x in layers}
    for name, module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1].lower()
        if isinstance(module, nn.ModuleList) and leaf in _BLOCK_CONTAINERS and len(module) > 0:
            return [(f"{name}.{i}", block) for i, block in enumerate(module)
                    if not wanted or (i + 1) in wanted]
    return []


_HEAD_SIZE_ATTRS = ("head_dim", "attention_head_size")
_HEAD_COUNT_ATTRS = ("num_heads", "num_attention_heads", "n_heads", "n_head")
_QKV_CHILDREN = {"query", "key", "value", "q_proj", "k_proj", "v_proj",
                 "q_lin", "k_lin", "v_lin", "c_attn", "qkv_proj", "Wqkv"}


def core_attention_modules(model: nn.Module,
                           layers: tuple[int, ...] = ()) -> list[tuple[str, nn.Module]]:
    """Return the modules that compute attention scores.

    These are the modules that own the Q/K/V projections: ``BertSelfAttention``,
    ``DistilBertSelfAttention``, ``GPT2Attention``, ``LlamaAttention`` and
    similar. Wrapper modules (``BertAttention``) and projections are left out.
    """
    out = []
    for name, module in model.named_modules():
        if not name or not matches_layer(name, layers):
            continue
        children = {child for child, _ in module.named_children()}
        if children & _QKV_CHILDREN:
            out.append((name, module))
    return out


def _attn_implementation(model: nn.Module) -> str | None:
    return getattr(getattr(model, "config", None), "_attn_implementation", None)


def _switchable_backend(model: nn.Module) -> bool:
    """True when the attention backend can change after the model is built.

    Models that pick their attention class at construction (GPT-Neo, for
    example) keep that class when the configuration changes later.
    """
    return bool(getattr(type(model), "_supports_attention_backend", False)) \
        and hasattr(model, "set_attn_implementation")


def _restore_attrs(backups: list[tuple[Any, str, Any]]) -> None:
    for obj, attr, value in reversed(backups):
        setattr(obj, attr, value)
    backups.clear()


def _first_tensor_out(output: Any, fn: Callable[[torch.Tensor], torch.Tensor]) -> Any:
    if torch.is_tensor(output):
        return fn(output)
    if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
        return (fn(output[0]),) + tuple(output[1:])
    raise RuntimeError(f"cannot locate the output tensor in {type(output).__name__}")


def _first_tensor_in(args: tuple, kwargs: dict) -> torch.Tensor | None:
    for a in args:
        if torch.is_tensor(a):
            return a
    for key in ("hidden_states", "query", "input", "x"):
        if torch.is_tensor(kwargs.get(key)):
            return kwargs[key]
    return None


class _ForwardWrapFault(FaultInjector):
    """Wrap ``forward`` on selected modules and restore it on exit."""

    target_layers: tuple[int, ...] = ()
    param_value: Any | None = None

    def __init__(self, model: nn.Module):
        super().__init__(model)
        self._wrapped: list[tuple[nn.Module, Any, bool]] = []

    def modules_to_wrap(self, model: nn.Module) -> list[nn.Module]:
        raise NotImplementedError

    def wrap(self, module: nn.Module, original: Callable[..., Any]) -> Callable[..., Any]:
        raise NotImplementedError

    def _set_forward(self, module: nn.Module, fn: Callable[..., Any]) -> None:
        had_instance_forward = "forward" in module.__dict__
        self._wrapped.append((module, module.__dict__.get("forward"), had_instance_forward))
        module.forward = fn

    def _apply(self, model: nn.Module) -> None:
        targets = self.modules_to_wrap(model)
        if not targets:
            raise ValueError(f"{self.operator_id} found no compatible modules")
        for module in targets:
            self._set_forward(module, self.wrap(module, module.forward))

    def _undo(self, model: nn.Module) -> None:
        for module, previous, had_instance_forward in reversed(self._wrapped):
            if had_instance_forward:
                module.forward = previous
            else:
                module.__dict__.pop("forward", None)
        self._wrapped.clear()


def _bind(original: Callable[..., Any], args: tuple, kwargs: dict):
    try:
        sig = inspect.signature(original)
        bound = sig.bind_partial(*args, **kwargs)
    except (TypeError, ValueError):
        return None
    return bound


# ── SDS / KMD / QHD: attention module attributes ─────────────────────────
_DROPOUT_CONFIG_ATTRS = ("attention_probs_dropout_prob", "attention_dropout", "attn_pdrop")


def kmd_values(value: Any) -> tuple[float | None, float]:
    """Split a KMD parameter into ``(p_cfg, p_kern)``.

    A pair sets both values. A scalar sets ``p_kern`` and keeps the
    model's configured dropout as ``p_cfg``.
    """
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"KMD expects (p_cfg, p_kern), got {value!r}")
        return float(value[0]), float(value[1])
    return None, float(value if value is not None else 0.2)


class AttentionAttributeFault(FaultInjector):
    operator_id: str
    target_layers: tuple[int, ...] = ()
    param_value: Any | None = None

    def __init__(self, model: nn.Module):
        super().__init__(model)
        self._backups: list[tuple[Any, str, Any]] = []

    def _set(self, obj: Any, attr: str, value: Any) -> None:
        self._backups.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, value)

    def _apply(self, model: nn.Module) -> None:
        targets = core_attention_modules(model, self.target_layers)
        op = self.operator_id
        if op == "KMD":
            self._apply_kmd(model, targets)
            return
        if op == "QHD" and any("rotary" in n.lower() for n, _ in model.named_modules()):
            raise ValueError(
                "QHD does not apply to rotary-position models: the rotary "
                "tables are built for the original head size")
        changed = 0
        for _name, module in targets:
            if op == "SDS":
                # transformers >= 4.48 passes ``module.scaling`` to every
                # attention backend. Older releases hard-code the scale
                # inside each class, so there is nothing to change there.
                scaling = getattr(module, "scaling", None)
                if isinstance(scaling, (int, float)) and scaling != 1.0:
                    self._set(module, "scaling", 1.0)
                    changed += 1
            elif op == "QHD":
                changed += self._repartition_heads(module)
        if changed == 0:
            raise ValueError(f"{op} found no compatible attention modules")

    def _apply_kmd(self, model: nn.Module, targets: list[tuple[str, nn.Module]]) -> None:
        p_cfg, p_kern = kmd_values(self.param_value)
        kernel_slots: list[tuple[Any, str, float]] = []
        for _name, module in targets:
            for attr in ("attention_dropout", "dropout_prob", "attn_pdrop"):
                value = getattr(module, attr, None)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    kernel_slots.append((module, attr, float(value)))
            for child_name in ("dropout", "attn_dropout", "attention_dropout"):
                child = getattr(module, child_name, None)
                if isinstance(child, nn.Dropout):
                    kernel_slots.append((child, "p", float(child.p)))
        if not kernel_slots:
            raise ValueError("KMD found no compatible attention modules")
        stated = [p_cfg] if p_cfg is not None else [old for _o, _a, old in kernel_slots]
        if all(abs(v - p_kern) < 1e-12 for v in stated):
            raise ValueError("KMD p_kern equals the configured attention dropout, "
                             "so nothing is mismatched")
        cfg = getattr(model, "config", None)
        if p_cfg is not None and cfg is not None:
            for attr in _DROPOUT_CONFIG_ATTRS:
                if isinstance(getattr(cfg, attr, None), (int, float)):
                    self._set(cfg, attr, p_cfg)
        for obj, attr, _old in kernel_slots:
            self._set(obj, attr, p_kern)

    def _repartition_heads(self, module: nn.Module) -> int:
        split = str(self.param_value or "half_heads")
        for attr in _HEAD_SIZE_ATTRS:
            size = getattr(module, attr, None)
            if not isinstance(size, int) or size <= 0:
                continue
            h_attr_found = next((a for a in _HEAD_COUNT_ATTRS
                                 if isinstance(getattr(module, a, None), int)), None)
            heads = getattr(module, h_attr_found) if h_attr_found else None
            total = size * heads if heads else None
            if split == "half_heads":
                new = size * 2
            elif split == "double_heads":
                if size % 2:
                    raise ValueError("QHD double_heads needs an even head size")
                new = size // 2
            elif split == "single_head":
                if total is None:
                    raise ValueError("QHD single_head needs the module's head count")
                new = total
            else:
                raise ValueError(f"unknown QHD split {split!r}")
            if total is not None and total % new:
                raise ValueError(f"QHD split {split!r} is not broadcast-compatible "
                                 f"with d_model={total}")
            self._set(module, attr, new)
            # Keep the head count consistent with the new head size.
            # Older transformers reshape with both values.
            if h_attr_found and total:
                self._set(module, h_attr_found, total // new)
            return 1
        return 0

    def _undo(self, model: nn.Module) -> None:
        _restore_attrs(self._backups)


# ── KSB: forced fallback to the non-optimized backend ────────────────────
class EagerBackendFault(FaultInjector):
    """KSB: switch an optimized attention backend to the eager path."""
    operator_id = "KSB"
    target_layers: tuple[int, ...] = ()
    param_value: Any | None = None

    def __init__(self, model: nn.Module):
        super().__init__(model)
        self._previous: Any = None
        self._switched = False

    def _apply(self, model: nn.Module) -> None:
        current = _attn_implementation(model)
        if current in (None, "eager"):
            raise ValueError("KSB found no optimized attention backend to fall back "
                             f"from (current backend: {current!r})")
        if not _switchable_backend(model):
            raise ValueError("KSB found no runtime attention-backend switch: the "
                             "model fixes its attention class when it is built")
        model.set_attn_implementation("eager")
        self._previous = current
        self._switched = True

    def _undo(self, model: nn.Module) -> None:
        if not self._switched:
            return
        model.set_attn_implementation(self._previous)
        self._switched = False


# ── KMC: reduced-memory chunked attention ────────────────────────────────
CHUNKED_ATTENTION = "defaultplusplus_chunked"
_KMC_CHUNKS = 8


def chunked_attention_forward(module: nn.Module, query: torch.Tensor, key: torch.Tensor,
                              value: torch.Tensor, attention_mask: torch.Tensor | None,
                              dropout: float = 0.0, scaling: float | None = None,
                              is_causal: bool | None = None,
                              position_bias: torch.Tensor | None = None,
                              **kwargs: Any) -> tuple[torch.Tensor, None]:
    """Attention computed over key blocks with a running softmax.

    The full (query x key) score matrix is never built, which is how
    memory-efficient kernels save memory. Like those kernels, it returns
    no attention weights.
    """
    groups = getattr(module, "num_key_value_groups", 1) or 1
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    q_len, k_len = query.shape[2], key.shape[2]
    neg = torch.finfo(query.dtype).min
    mask = None
    if attention_mask is not None:
        mask = attention_mask[..., :k_len]
        if mask.dtype == torch.bool:
            mask = torch.where(mask, 0.0, neg).to(query.dtype)
    elif (is_causal if is_causal is not None else getattr(module, "is_causal", False)) and q_len > 1:
        allowed = torch.ones(q_len, k_len, dtype=torch.bool, device=query.device).tril(k_len - q_len)
        mask = torch.where(allowed, 0.0, neg).to(query.dtype)

    shape = query.shape[:-1] + (1,)
    running_max = torch.full(shape, float("-inf"), dtype=query.dtype, device=query.device)
    running_sum = torch.zeros(shape, dtype=query.dtype, device=query.device)
    acc = torch.zeros(query.shape[:-1] + (value.shape[-1],), dtype=query.dtype, device=query.device)
    step = max(1, -(-k_len // _KMC_CHUNKS))
    for start in range(0, k_len, step):
        end = min(start + step, k_len)
        scores = torch.matmul(query, key[:, :, start:end].transpose(-1, -2)) * scaling
        if position_bias is not None:
            scores = scores + position_bias[..., start:end]
        if mask is not None:
            scores = scores + mask[..., start:end]
        new_max = torch.maximum(running_max, scores.amax(dim=-1, keepdim=True))
        safe_max = torch.where(torch.isinf(new_max), torch.zeros_like(new_max), new_max)
        correction = torch.exp(running_max - safe_max)
        probs = torch.exp(scores - safe_max)
        running_sum = running_sum * correction + probs.sum(dim=-1, keepdim=True)
        if dropout and module.training:
            probs = F.dropout(probs, p=dropout, training=True)
        acc = acc * correction + torch.matmul(probs, value[:, :, start:end])
        running_max = new_max
    out = acc / running_sum.clamp_min(torch.finfo(query.dtype).tiny)
    return out.transpose(1, 2).contiguous(), None


def _register_chunked_attention() -> bool:
    try:
        from transformers import AttentionInterface
        from transformers.masking_utils import AttentionMaskInterface, eager_mask
    except ImportError:
        return False
    AttentionInterface.register(CHUNKED_ATTENTION, chunked_attention_forward)
    # The eager mask is always a full additive mask, so the chunked path
    # never has to infer causality from a missing mask.
    AttentionMaskInterface.register(CHUNKED_ATTENTION, eager_mask)
    return True


class ChunkedKernelFault(FaultInjector):
    """KMC: force the attention kernel onto a reduced-memory chunked path.

    The kernel splits the keys into blocks and combines them with a
    running softmax, so it never builds the full score matrix and returns
    no attention weights. Restores the previous backend on exit.
    """
    operator_id = "KMC"
    target_layers: tuple[int, ...] = ()
    param_value: Any | None = None

    def __init__(self, model: nn.Module):
        super().__init__(model)
        self._previous: Any = None
        self._switched = False

    def _apply(self, model: nn.Module) -> None:
        cfg = getattr(model, "config", None)
        if cfg is None or not _switchable_backend(model) or not _register_chunked_attention():
            raise ValueError("KMC found no runtime attention-backend switch: the "
                             "model fixes its attention class when it is built")
        self._previous = getattr(cfg, "_attn_implementation", None) or "eager"
        model.set_attn_implementation(CHUNKED_ATTENTION)
        self._switched = True

    def _undo(self, model: nn.Module) -> None:
        if not self._switched:
            return
        model.set_attn_implementation(self._previous)
        self._switched = False


# ── KFT / MCB / VEC: wrapped attention forward ───────────────────────────
class AttentionInputFault(_ForwardWrapFault):
    operator_id: str

    def modules_to_wrap(self, model: nn.Module) -> list[nn.Module]:
        return [m for _, m in core_attention_modules(model, self.target_layers)]

    def _apply(self, model: nn.Module) -> None:
        if self.operator_id == "KFT" and str(self.param_value or "dtype") == "layout" \
                and _attn_implementation(model) in (None, "eager"):
            raise ValueError("KFT layout found no optimized attention kernel to fall "
                             "back from: the eager path accepts any memory layout")
        super()._apply(model)

    def wrap(self, module: nn.Module, original: Callable[..., Any]) -> Callable[..., Any]:
        op = self.operator_id
        value = self.param_value

        def _forward(*args: Any, **kwargs: Any) -> Any:
            bound = _bind(original, args, kwargs)
            if bound is None:
                return original(*args, **kwargs)
            hidden = bound.arguments.get("hidden_states")
            if op == "KFT" and torch.is_tensor(hidden):
                if str(value or "dtype") == "layout":
                    # Same values, non-contiguous memory: kernels that need a
                    # contiguous layout fall back to another path.
                    shifted = hidden.transpose(0, 1).contiguous().transpose(0, 1)
                    bound.arguments["hidden_states"] = shifted
                else:
                    bound.arguments["hidden_states"] = hidden.to(torch.bfloat16).to(hidden.dtype)
            elif op in ("MCB", "VEC") and torch.is_tensor(hidden) and hidden.dim() == 3:
                if "attention_mask" in inspect.signature(original).parameters:
                    new_mask = _edit_mask(op, module, bound.arguments.get("attention_mask"),
                                          hidden, value)
                    if new_mask is not None:
                        bound.arguments["attention_mask"] = new_mask
            causal = getattr(module, "bias", None)
            if op == "MCB" and torch.is_tensor(causal) and causal.dtype == torch.bool \
                    and causal.dim() == 4:
                # Some decoders (GPT-Neo) also apply a causal buffer of their
                # own, which is weakened at the same positions.
                n = causal.shape[-1]
                weakened = causal | (_future(n, causal.device)
                                     & _mcb_picked(n, n, value, causal.device))
                module.bias = weakened
                try:
                    return original(*bound.args, **bound.kwargs)
                finally:
                    module.bias = causal
            return original(*bound.args, **bound.kwargs)

        return _forward


def _edit_mask(op: str, module: nn.Module, mask: Any, hidden: torch.Tensor,
               value: Any) -> torch.Tensor | None:
    """Return the edited 4-D mask, or ``None`` to leave the call unchanged."""
    q_len = hidden.shape[1]
    if torch.is_tensor(mask):
        if mask.dim() != 4 or mask.shape[-1] != q_len or mask.shape[-2] != q_len:
            return None  # cached decoding or an unknown layout
        if mask.dtype == torch.bool:
            allowed = mask
        else:
            allowed = mask > torch.finfo(mask.dtype).min / 2
    elif mask is None:
        if op == "MCB":
            allowed = torch.ones(q_len, q_len, dtype=torch.bool, device=hidden.device).tril()
        else:
            allowed = torch.ones(q_len, q_len, dtype=torch.bool, device=hidden.device)
        allowed = allowed[None, None]
    else:
        return None

    future = _future(q_len, hidden.device)
    if op == "MCB":
        # The last query row of a causal mask sees every non-padding key.
        valid_keys = allowed[..., -1:, :]
        picked = _mcb_picked(q_len, q_len, value, hidden.device)
        allowed = allowed | (future & picked & valid_keys)
    else:  # VEC
        allowed = allowed & ~future

    eager = getattr(getattr(module, "config", None), "_attn_implementation", None) == "eager"
    if torch.is_tensor(mask) and mask.dtype != torch.bool:
        return torch.where(allowed, torch.zeros((), dtype=mask.dtype, device=mask.device),
                           torch.full((), torch.finfo(mask.dtype).min, dtype=mask.dtype,
                                      device=mask.device))
    if mask is None and eager:
        dtype = hidden.dtype
        return torch.where(allowed, torch.zeros((), dtype=dtype, device=hidden.device),
                           torch.full((), torch.finfo(dtype).min, dtype=dtype,
                                      device=hidden.device))
    return allowed


def _future(n: int, device: torch.device) -> torch.Tensor:
    return torch.ones(n, n, dtype=torch.bool, device=device).triu(1)


def _mcb_picked(rows: int, cols: int, value: Any, device: torch.device) -> torch.Tensor:
    """Positions MCB makes visible, a fraction ``visibility`` of all pairs.

    Position (i, j) is picked from a fixed hash of i and j, so the same
    positions are picked for every sequence length and every mask.
    """
    frac = float(value if value is not None else 0.1)
    i = torch.arange(rows, device=device).unsqueeze(1)
    j = torch.arange(cols, device=device).unsqueeze(0)
    h = (i * 73856093) ^ (j * 19349663)
    return (h % 10007).to(torch.float32) / 10007.0 < frac


# ── SPD / SUC / VSH: the pre-softmax score tensor ────────────────────────
class ScoreTensorFault(_ForwardWrapFault):
    """Act on the score tensor that the eager attention path builds.

    While a targeted attention module runs, the softmax it applies to
    ``QK^T / sqrt(d_k) + M`` is intercepted. SPD applies dropout with
    probability ``p`` to the scores before softmax. SUC casts the scores
    to fp16 before softmax. VSH masks every head except the first after
    softmax, so one effective head remains and the output keeps its shape.
    """
    operator_id: str

    def modules_to_wrap(self, model: nn.Module) -> list[nn.Module]:
        return [m for _, m in core_attention_modules(model, self.target_layers)]

    def _apply(self, model: nn.Module) -> None:
        impl = _attn_implementation(model)
        if impl not in (None, "eager"):
            raise ValueError(f"{self.operator_id} acts on the score tensor, which only "
                             f"the eager attention path builds (backend: {impl!r})")
        super()._apply(model)

    def wrap(self, module: nn.Module, original: Callable[..., Any]) -> Callable[..., Any]:
        op = self.operator_id
        p = float(self.param_value if self.param_value is not None else 0.1)

        def _forward(*args: Any, **kwargs: Any) -> Any:
            real_softmax = torch.nn.functional.softmax
            calls: list[int] = []

            def faulty_softmax(scores: torch.Tensor, *s_args: Any, **s_kwargs: Any):
                calls.append(1)
                if op == "SPD":
                    scores = F.dropout(scores, p=p, training=module.training)
                elif op == "SUC":
                    if scores.dtype == torch.float16:
                        raise RuntimeError("SUC found the scores already in fp16")
                    scores = scores.to(torch.float16).to(scores.dtype)
                probs = real_softmax(scores, *s_args, **s_kwargs)
                if op == "VSH":
                    if probs.dim() != 4 or probs.shape[1] < 2:
                        raise RuntimeError("VSH needs (batch, heads, query, key) "
                                           "probabilities with at least two heads")
                    keep = torch.zeros(probs.shape[1], dtype=probs.dtype, device=probs.device)
                    keep[0] = 1
                    probs = probs * keep.view(1, -1, 1, 1)
                return probs

            torch.nn.functional.softmax = faulty_softmax
            try:
                out = original(*args, **kwargs)
            finally:
                torch.nn.functional.softmax = real_softmax
            if not calls:
                raise RuntimeError(f"{op} found no score tensor: the attention module "
                                   "did not apply softmax")
            return out

        return _forward


# ── KRP: reduced-precision attention-kernel math ─────────────────────────
def _round_to_tf32(t: torch.Tensor) -> torch.Tensor:
    """Round float32 values to tf32 (10 explicit mantissa bits).

    The rounding matches what tf32 tensor cores do to matrix-product
    operands before accumulating in float32. The gradient passes through
    unchanged.
    """
    if t.dtype != torch.float32:
        raise RuntimeError(f"tf32 rounding needs float32 operands, got {t.dtype}")
    bits = t.detach().contiguous().view(torch.int32)
    rounded = ((bits + 0x1000) & -0x2000).view(torch.float32)
    return t + (rounded - t.detach())


class KernelPrecisionFault(_ForwardWrapFault):
    """KRP: run the matrix products of the attention kernel at reduced precision.

    ``fp16`` and ``bf16`` cast the operands of ``QK^T`` and of the
    probability-value product (or of scaled dot-product attention) to that
    type and cast the result back. ``tf32`` rounds the operands to tf32 and
    accumulates in float32.
    """
    operator_id = "KRP"

    def modules_to_wrap(self, model: nn.Module) -> list[nn.Module]:
        return [m for _, m in core_attention_modules(model, self.target_layers)]

    def _mode(self) -> str:
        mode = str(self.param_value or "tf32").lower()
        mode = {"float16": "fp16", "half": "fp16", "bfloat16": "bf16"}.get(mode, mode)
        if mode not in ("tf32", "fp16", "bf16"):
            raise ValueError(f"KRP precision must be tf32, fp16 or bf16, got {mode!r}")
        return mode

    def _apply(self, model: nn.Module) -> None:
        self._mode()
        super()._apply(model)

    def wrap(self, module: nn.Module, original: Callable[..., Any]) -> Callable[..., Any]:
        mode = self._mode()
        low = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(mode)

        def reduce(t: Any) -> Any:
            if not torch.is_tensor(t) or not t.is_floating_point():
                return t
            if mode == "tf32":
                return _round_to_tf32(t)
            if t.dtype in (torch.float16, torch.bfloat16):
                raise RuntimeError(f"KRP {mode} found operands already in {t.dtype}")
            return t.to(low)

        def _forward(*args: Any, **kwargs: Any) -> Any:
            real_matmul = torch.matmul
            real_sdpa = F.scaled_dot_product_attention
            calls: list[int] = []

            def matmul(a: torch.Tensor, b: torch.Tensor, *rest: Any, **kw: Any):
                calls.append(1)
                return real_matmul(reduce(a), reduce(b), *rest, **kw).to(a.dtype)

            def sdpa(q, k, v, attn_mask=None, *rest: Any, **kw: Any):
                calls.append(1)
                q2, k2, v2 = reduce(q), reduce(k), reduce(v)
                if torch.is_tensor(attn_mask) and attn_mask.is_floating_point():
                    attn_mask = attn_mask.to(q2.dtype)
                return real_sdpa(q2, k2, v2, attn_mask, *rest, **kw).to(q.dtype)

            torch.matmul = matmul
            F.scaled_dot_product_attention = sdpa
            try:
                out = original(*args, **kwargs)
            finally:
                torch.matmul = real_matmul
                F.scaled_dot_product_attention = real_sdpa
            if not calls:
                raise RuntimeError("KRP found no attention matrix product to run "
                                   "at reduced precision")
            return out

        return _forward


# ── QSW: swapped query and key projections ───────────────────────────────
_Q_NAMES = ("query", "q_proj", "q_lin")
_K_NAMES = ("key", "k_proj", "k_lin")
_FUSED_QKV_NAMES = ("c_attn", "qkv_proj", "Wqkv")


class QKSwapFault(_ForwardWrapFault):
    """QSW: the query projection returns the key projection's output and
    the key projection returns the query projection's output.

    Fused projections (GPT-2 ``c_attn``) swap the Q and K blocks of their
    output. Q and K are swapped only when their outputs have the same
    shape, so grouped-query models with fewer key heads are not
    compatible.
    """
    operator_id = "QSW"

    def _pairs(self, model: nn.Module) -> list[tuple[str, list[nn.Module]]]:
        pairs: list[tuple[str, list[nn.Module]]] = []
        for _name, attn in core_attention_modules(model, self.target_layers):
            children = dict(attn.named_children())
            q = next((children[n] for n in _Q_NAMES if n in children), None)
            k = next((children[n] for n in _K_NAMES if n in children), None)
            fused = next((children[n] for n in _FUSED_QKV_NAMES if n in children), None)
            if q is not None and k is not None:
                qw, kw = getattr(q, "weight", None), getattr(k, "weight", None)
                if torch.is_tensor(qw) and torch.is_tensor(kw) and qw.shape == kw.shape:
                    pairs.append(("split", [q, k]))
            elif fused is not None:
                pairs.append(("fused", [fused]))
        return pairs

    def modules_to_wrap(self, model: nn.Module) -> list[nn.Module]:
        return [m for _kind, mods in self._pairs(model) for m in mods]

    def _apply(self, model: nn.Module) -> None:
        pairs = self._pairs(model)
        if not pairs:
            raise ValueError("QSW found no compatible Q/K projection pair")
        for kind, mods in pairs:
            if kind == "split":
                q, k = mods
                q_original, k_original = q.forward, k.forward
                self._set_forward(q, lambda *a, _f=k_original, **kw: _f(*a, **kw))
                self._set_forward(k, lambda *a, _f=q_original, **kw: _f(*a, **kw))
            else:
                fused = mods[0]

                def _swap(*a: Any, _f=fused.forward, **kw: Any) -> torch.Tensor:
                    out = _f(*a, **kw)
                    if out.shape[-1] % 3:
                        raise RuntimeError("fused QKV output does not split into "
                                           "three equal blocks")
                    q_out, k_out, v_out = out.chunk(3, dim=-1)
                    return torch.cat((k_out, q_out, v_out), dim=-1)

                self._set_forward(fused, _swap)


# ── POE / PSI / PTL: positional information ──────────────────────────────
def positional_modules(model: nn.Module) -> list[nn.Module]:
    """Return the position-embedding tables and rotary-embedding modules."""
    out = []
    for name, module in model.named_modules():
        if not name:
            continue
        leaf = name.rsplit(".", 1)[-1].lower()
        if isinstance(module, nn.Embedding) and ("position" in leaf or leaf in
                                                 ("wpe", "embed_positions")):
            out.append(module)
        elif "rotary" in leaf:
            out.append(module)
    return out


class PositionIdFault(_ForwardWrapFault):
    operator_id: str

    def modules_to_wrap(self, model: nn.Module) -> list[nn.Module]:
        return positional_modules(model)

    def _apply(self, model: nn.Module) -> None:
        if self.operator_id == "PSI" and not any(isinstance(m, nn.Embedding)
                                                 for m in positional_modules(model)):
            raise ValueError("PSI found no absolute position table: rotary positions "
                             "are relative, so a uniform shift leaves attention unchanged")
        if self.operator_id == "PTL":
            cutoff = int(self.param_value if self.param_value is not None else 48)
            if cutoff < 1:
                raise ValueError("PTL cutoff must retain at least one position")
            tables = [m for m in positional_modules(model) if isinstance(m, nn.Embedding)]
            if tables and all(cutoff >= m.num_embeddings for m in tables):
                raise ValueError(f"PTL cutoff {cutoff} keeps every supported position")
        super()._apply(model)

    def wrap(self, module: nn.Module, original: Callable[..., Any]) -> Callable[..., Any]:
        op = self.operator_id
        value = self.param_value
        limit = module.num_embeddings - 1 if isinstance(module, nn.Embedding) else None

        def edit(t: Any) -> Any:
            if not torch.is_tensor(t) or t.is_floating_point() or t.dtype == torch.bool:
                return t
            if op == "PSI":
                t = t + int(value if value is not None else 1)
            else:
                cutoff = int(value if value is not None else 48)
                t = torch.clamp(t, max=max(cutoff - 1, 0))
            if limit is not None:
                t = torch.clamp(t, min=0, max=limit)
            return t

        def _forward(*args: Any, **kwargs: Any) -> Any:
            args = tuple(edit(a) for a in args)
            kwargs = {k: edit(v) for k, v in kwargs.items()}
            return original(*args, **kwargs)

        return _forward


class PositionalOmitFault(_ForwardWrapFault):
    """POE: remove the positional contribution while keeping shapes.

    Position-embedding tables return zeros. Rotary modules return the
    identity rotation (cos = 1, sin = 0).
    """
    operator_id = "POE"

    def modules_to_wrap(self, model: nn.Module) -> list[nn.Module]:
        return positional_modules(model)

    def wrap(self, module: nn.Module, original: Callable[..., Any]) -> Callable[..., Any]:
        rotary = not isinstance(module, nn.Embedding)

        def _forward(*args: Any, **kwargs: Any) -> Any:
            out = original(*args, **kwargs)
            if rotary:
                if not (isinstance(out, tuple) and len(out) == 2):
                    raise RuntimeError("POE expects a rotary module to return (cos, sin)")
                cos, sin = out
                return torch.ones_like(cos), torch.zeros_like(sin)
            return torch.zeros_like(out)

        return _forward


# ── RRS / RSR / RIN: the skip connection of each sublayer ────────────────
# Pre-norm blocks (GPT-2, GPT-Neo, Llama): the skip value is the input of
# the norm that feeds the sublayer, and the sublayer output is added to it.
_PRE_NORM_PAIRS = (("ln_1", "attn"), ("ln_2", "mlp"),
                   ("input_layernorm", "self_attn"), ("post_attention_layernorm", "mlp"))
# Post-norm blocks whose sublayer input is the skip value (DistilBERT).
_POST_NORM_SUBLAYERS = (("sa_layer_norm", "attention"), ("output_layer_norm", "ffn"))


def _signature_params(module: nn.Module) -> set[str]:
    try:
        return set(inspect.signature(module.forward).parameters)
    except (TypeError, ValueError):
        return set()


class ResidualPathFault(_ForwardWrapFault):
    """Change the skip connection ``x`` in ``sublayer(x) + x``.

    RRS replaces ``x`` with zeros, which removes the skip connection.
    RSR replaces ``x`` with ``factor * x``. RIN replaces ``x`` with
    ``x + N(0, sigma^2)``. The sublayer output keeps its shape.

    BERT-style blocks pass the skip value to their output modules as
    ``input_tensor``, which is edited directly. Pre-norm blocks record
    the input of the norm and correct the sublayer output by
    ``g(x) - x``. Post-norm blocks whose sublayer input is the skip value
    correct the sublayer output the same way.
    """
    operator_id: str

    def _skip(self, x: torch.Tensor) -> torch.Tensor:
        op = self.operator_id
        if op == "RRS":
            return torch.zeros_like(x)
        if op == "RSR":
            return x * float(self.param_value if self.param_value is not None else 1.5)
        sigma = float(self.param_value if self.param_value is not None else 0.01)
        return x + torch.randn_like(x) * sigma

    def _plan(self, model: nn.Module) -> list[tuple[str, nn.Module, dict]]:
        plan: list[tuple[str, nn.Module, dict]] = []
        for _name, block in transformer_blocks(model, self.target_layers):
            skip_arg = [m for _n, m in block.named_modules()
                        if "input_tensor" in _signature_params(m)]
            if skip_arg:
                plan.extend(("skip_arg", m, {}) for m in skip_arg)
                continue
            found = False
            for norm_name, sub_name in _PRE_NORM_PAIRS:
                norm, sub = getattr(block, norm_name, None), getattr(block, sub_name, None)
                if isinstance(norm, nn.Module) and isinstance(sub, nn.Module):
                    slot: dict = {}
                    plan.append(("record", norm, slot))
                    plan.append(("adjust_slot", sub, slot))
                    found = True
            if found:
                continue
            for norm_name, sub_name in _POST_NORM_SUBLAYERS:
                norm, sub = getattr(block, norm_name, None), getattr(block, sub_name, None)
                if isinstance(norm, nn.Module) and isinstance(sub, nn.Module):
                    plan.append(("adjust_self", sub, {}))
        return plan

    def modules_to_wrap(self, model: nn.Module) -> list[nn.Module]:
        return [m for _role, m, _slot in self._plan(model)]

    def _apply(self, model: nn.Module) -> None:
        plan = self._plan(model)
        if not plan:
            raise ValueError(f"{self.operator_id} found no residual branch to act on")
        for role, module, slot in plan:
            self._set_forward(module, self._make(role, module.forward, slot))

    def _make(self, role: str, original: Callable[..., Any], slot: dict) -> Callable[..., Any]:
        if role == "skip_arg":
            def _forward(*args: Any, **kwargs: Any) -> Any:
                bound = _bind(original, args, kwargs)
                if bound is None or not torch.is_tensor(bound.arguments.get("input_tensor")):
                    raise RuntimeError(f"{self.operator_id} found no skip tensor")
                bound.arguments["input_tensor"] = self._skip(bound.arguments["input_tensor"])
                return original(*bound.args, **bound.kwargs)
            return _forward

        if role == "record":
            def _forward(*args: Any, **kwargs: Any) -> Any:
                slot["x"] = _first_tensor_in(args, kwargs)
                return original(*args, **kwargs)
            return _forward

        def _forward(*args: Any, **kwargs: Any) -> Any:
            x = slot.pop("x", None) if role == "adjust_slot" else _first_tensor_in(args, kwargs)
            if x is None:
                raise RuntimeError(f"{self.operator_id} found no skip tensor")
            out = original(*args, **kwargs)
            delta = self._skip(x) - x
            return _first_tensor_out(out, lambda y: y + delta)
        return _forward


# ── FRG / NWD / RGC: gradient hooks ──────────────────────────────────────
_FFN_TOKENS = (".intermediate.dense.", ".output.dense.", ".ffn.", ".mlp.",
               ".feed_forward.", ".fc1.", ".fc2.")
_ATTENTION_TOKENS = (".attention.", ".attn.", ".self_attn.", ".crossattention.")


def is_ffn_weight(name: str) -> bool:
    """Return True for the FFN weight matrices W1 and W2 of a block.

    Attention output projections (``attention.output.dense``,
    ``attn.c_proj``) and biases are excluded.
    """
    low = "." + name.lower()
    if not low.endswith(".weight"):
        return False
    if any(tok in low for tok in _ATTENTION_TOKENS):
        return False
    return block_index(name) is not None and any(tok in low for tok in _FFN_TOKENS)


def _norm_params(model: nn.Module, layers: tuple[int, ...]) -> list[torch.nn.Parameter]:
    out = []
    for name, module in model.named_modules():
        kind = type(module).__name__.lower()
        if not (isinstance(module, nn.LayerNorm) or "norm" in kind):
            continue
        if not matches_layer(name, layers):
            continue
        out.extend(p for p in module.parameters(recurse=False) if p.requires_grad)
    return out


class GradientHookFault(FaultInjector):
    """FRG, NWD and RGC act on gradients after every backward pass.

    FRG and NWD add ``coef * theta`` to the gradient of their parameters,
    which is the L2 (coupled weight-decay) coefficient an optimizer
    applies. The shared fine-tuning setup uses no weight decay, so the
    coefficient replaces zero.

    RGC replaces the max-norm clipping threshold. Inside a training loop
    that clips on its own (the HuggingFace Trainer), set
    ``trainer_managed = True`` before entering and pass
    ``replacement_max_grad_norm`` to that loop, so the loop clips once at
    the replacement threshold.
    """
    operator_id: str
    target_layers: tuple[int, ...] = ()
    param_value: Any | None = None
    trainer_managed: bool = False

    def __init__(self, model: nn.Module):
        super().__init__(model)
        self._handles: list[Any] = []
        self._pending = False
        self.replacement_max_grad_norm: float | None = None

    def _apply(self, model: nn.Module) -> None:
        op = self.operator_id
        if op == "FRG":
            coef = float(self.param_value if self.param_value is not None else 1e-3)
            if coef == 0.0:
                raise ValueError("FRG with coefficient 0 adds no penalty")
            params = [p for n, p in model.named_parameters()
                      if p.requires_grad and is_ffn_weight(n)
                      and matches_layer(n, self.target_layers)]
            if not params:
                raise ValueError("FRG found no trainable parameters to act on")
            self._add_l2(params, coef)
        elif op == "NWD":
            coef = float(self.param_value if self.param_value is not None else 1e-2)
            if coef == 0.0:
                raise ValueError("NWD with coefficient 0 adds no decay")
            params = _norm_params(model, self.target_layers)
            if not params:
                raise ValueError("NWD found no trainable parameters to act on")
            self._add_l2(params, coef)
        elif op == "RGC":
            value = float(self.param_value if self.param_value is not None else 0.5)
            if value <= 0:
                raise ValueError("RGC needs a positive clipping threshold")
            params = [p for p in model.parameters() if p.requires_grad]
            if not params:
                raise ValueError("RGC found no trainable parameters to act on")
            self.replacement_max_grad_norm = value
            if not self.trainer_managed:
                self._clip(params, value)

    def _add_l2(self, params: list[torch.nn.Parameter], coef: float) -> None:
        def hook(p: torch.Tensor) -> None:
            if p.grad is not None and coef:
                p.grad.add_(p.detach(), alpha=coef)
        for p in params:
            self._handles.append(p.register_post_accumulate_grad_hook(hook))

    def _clip(self, params: list[torch.nn.Parameter], max_norm: float) -> None:
        def clip_all() -> None:
            self._pending = False
            grads = [p for p in params if p.grad is not None]
            if grads:
                torch.nn.utils.clip_grad_norm_(grads, max_norm)

        def hook(_p: torch.Tensor) -> None:
            # Clip once, after every gradient of this backward has landed.
            if not self._pending:
                self._pending = True
                torch.autograd.Variable._execution_engine.queue_callback(clip_all)

        for p in params:
            self._handles.append(p.register_post_accumulate_grad_hook(hook))

    def _undo(self, model: nn.Module) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ── RDR: residual-branch dropout ─────────────────────────────────────────
_RESIDUAL_DROPOUT_SUFFIXES = ("attention.output.dropout", "output.dropout",
                              "resid_dropout", "mlp.dropout", "ffn.dropout")


class ResidualDropoutFault(FaultInjector):
    operator_id = "RDR"
    target_layers: tuple[int, ...] = ()
    param_value: Any | None = None

    def __init__(self, model: nn.Module):
        super().__init__(model)
        self._backups: list[tuple[Any, str, Any]] = []
        self._handles: list[Any] = []

    def _apply(self, model: nn.Module) -> None:
        p = float(self.param_value if self.param_value is not None else 0.2)
        for name, module in model.named_modules():
            if not isinstance(module, nn.Dropout) or not matches_layer(name, self.target_layers):
                continue
            # Only dropout inside a block, on the residual branch.
            if block_index(name) is None:
                continue
            if name.endswith(_RESIDUAL_DROPOUT_SUFFIXES):
                self._backups.append((module, "p", module.p))
                module.p = p
        if self._backups:
            if all(old == p for _m, _a, old in self._backups):
                _restore_attrs(self._backups)
                self._backups.clear()
                raise ValueError("RDR p equals the model's own residual dropout, "
                                 "so nothing changes")
            return
        if p == 0.0:
            raise ValueError("RDR with p 0 adds no dropout")
        # No residual dropout modules (Llama, Mistral, Qwen2): drop out the
        # attention and MLP branch outputs before they reach the residual add.
        for name, module in model.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if leaf in ("self_attn", "mlp") and block_index(name) is not None \
                    and matches_layer(name, self.target_layers):
                def hook(mod: nn.Module, _inp: Any, out: Any) -> Any:
                    return _first_tensor_out(
                        out, lambda x: F.dropout(x, p=p, training=mod.training))
                self._handles.append(module.register_forward_hook(hook))
        if not self._handles:
            raise ValueError("RDR found no residual branch to act on")

    def _undo(self, model: nn.Module) -> None:
        _restore_attrs(self._backups)
        for h in self._handles:
            h.remove()
        self._handles.clear()
