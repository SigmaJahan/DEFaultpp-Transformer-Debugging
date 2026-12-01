"""Factory and implementations for the 52 DEForm operators.

Every operator resolves the exact unit its catalog entry names
(a projection, an FFN matrix, a norm, the output head, the skip
connection of a sublayer, the score tensor) and raises ``ValueError``
when the model has no such unit, so the configuration is discarded as
not applicable.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..._cache_compat import cache_kwarg_name, output_cache
from ..injection import DynamicFault, FaultInjector, StaticFault
from ..operators import OPERATORS
from .runtime_faults import (
    AttentionAttributeFault,
    AttentionInputFault,
    ChunkedKernelFault,
    EagerBackendFault,
    GradientHookFault,
    KernelPrecisionFault,
    PositionalOmitFault,
    PositionIdFault,
    QKSwapFault,
    ResidualDropoutFault,
    ResidualPathFault,
    ScoreTensorFault,
    _ForwardWrapFault,
    _bind,
    core_attention_modules,
    is_ffn_weight,
    matches_layer,
    transformer_blocks,
)


_CACHE_OPS = {"CST", "CDU", "COB", "CTR", "CLK"}
_MASK_OPS = {"MZM", "MIM", "MRM"}


class _OutputInterfaceFault(_ForwardWrapFault):
    """OOD: change the output dimension by ``dim_delta`` units.

    The output head returns ``dim_delta`` extra logits from a fixed random
    projection (positive delta) or drops its last ``|dim_delta|`` logits
    (negative delta). The model's label count or vocabulary size follows
    the new dimension, so the task loss reads every logit. A negative
    delta that removes a class the labels still use makes the loss fail,
    and the runner discards that configuration.
    """
    operator_id = "OOD"

    def __init__(self, model: nn.Module):
        super().__init__(model)
        self._attr_backups: list[tuple[Any, str, Any]] = []
        self._extra: torch.Tensor | None = None
        self._new_dim = 0

    def modules_to_wrap(self, model: nn.Module) -> list[nn.Module]:
        head = output_head(model)
        return [head] if head is not None else []

    def _set(self, obj: Any, attr: str, value: Any) -> None:
        self._attr_backups.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, value)

    def _apply(self, model: nn.Module) -> None:
        delta = int(self.param_value if self.param_value is not None else 1)
        if delta == 0:
            raise ValueError("OOD with dim_delta 0 changes nothing")
        head = output_head(model)
        weight = getattr(head, "weight", None)
        if head is None or not torch.is_tensor(weight) or weight.ndim != 2:
            raise ValueError("OOD found no output head")
        n_out, n_in = int(weight.shape[0]), int(weight.shape[1])
        self._new_dim = n_out + delta
        if self._new_dim < 1:
            raise ValueError(f"OOD dim_delta {delta} leaves no output unit")
        cfg = getattr(model, "config", None)
        if cfg is not None and getattr(cfg, "vocab_size", None) == n_out \
                and getattr(model, "num_labels", None) != n_out:
            self._set(cfg, "vocab_size", self._new_dim)
        elif getattr(model, "num_labels", None) == n_out:
            self._set(model, "num_labels", self._new_dim)
            if cfg is not None:
                for attr in ("id2label", "label2id"):
                    self._set(cfg, attr, dict(getattr(cfg, attr)))
                if getattr(cfg, "problem_type", None) is None:
                    self._set(cfg, "problem_type", "single_label_classification")
                cfg.num_labels = self._new_dim
        elif cfg is not None:
            raise ValueError("OOD found no label count or vocabulary size that "
                             "matches the output head")
        if delta > 0:
            gen = torch.Generator(device="cpu").manual_seed(0)
            self._extra = (torch.randn(delta, n_in, generator=gen) * 0.02).to(
                device=weight.device, dtype=weight.dtype)
        super()._apply(model)

    def wrap(self, module: nn.Module, original: Callable[..., Any]) -> Callable[..., Any]:
        def _forward(x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            out = original(x, *args, **kwargs)
            if self._extra is not None:
                extra = F.linear(x, self._extra.to(device=x.device, dtype=out.dtype))
                return torch.cat((out, extra), dim=-1)
            return out[..., :self._new_dim]
        return _forward

    def _undo(self, model: nn.Module) -> None:
        super()._undo(model)
        # Restoring ``id2label`` also restores the config's ``num_labels``,
        # which the config derives from it.
        for obj, attr, value in reversed(self._attr_backups):
            setattr(obj, attr, value)
        self._attr_backups.clear()
        self._extra = None


# Operators whose injector acts on attention settings, masks, scores,
# positions, residual paths, gradients, dropout or the attention kernel.
# See ``runtime_faults``.
_RUNTIME_OPS: dict[str, type[FaultInjector]] = {
    "SDS": AttentionAttributeFault,
    "KMD": AttentionAttributeFault,
    "QHD": AttentionAttributeFault,
    "KSB": EagerBackendFault,
    "KMC": ChunkedKernelFault,
    "KFT": AttentionInputFault,
    "MCB": AttentionInputFault,
    "VEC": AttentionInputFault,
    "KRP": KernelPrecisionFault,
    "SPD": ScoreTensorFault,
    "SUC": ScoreTensorFault,
    "VSH": ScoreTensorFault,
    "QSW": QKSwapFault,
    "POE": PositionalOmitFault,
    "PSI": PositionIdFault,
    "PTL": PositionIdFault,
    "RRS": ResidualPathFault,
    "RSR": ResidualPathFault,
    "RIN": ResidualPathFault,
    "FRG": GradientHookFault,
    "NWD": GradientHookFault,
    "RGC": GradientHookFault,
    "RDR": ResidualDropoutFault,
    "OOD": _OutputInterfaceFault,
}

# Static operators and the mutator each one applies.
_STATIC_MUTATORS: dict[str, str] = {
    "QZQ": "zero", "QZK": "zero", "QZV": "zero",
    "QTH": "tie_heads",
    "ETZ": "zero_rows", "ESW": "swap_rows", "ESS": "scale", "EZD": "zero_cols",
    "FSW": "scale", "FDN": "zero_rows", "FWI": "init",
    "NSG": "scale", "NZG": "zero", "NSB": "shift",
    "OZR": "zero_rows", "ORI": "init",
}

_ATTRIBUTE_OPS = {"QFG", "FCA", "NCE"}
_DYNAMIC_OPS = _MASK_OPS | {"OSL"} | _CACHE_OPS


def get_injector(operator_id: str,
                 *,
                 layers: Sequence[int] = (),
                 param_value: Any | None = None,
                 severity: str | None = None,
                 ) -> type[FaultInjector] | Callable[[nn.Module], FaultInjector]:
    """Return an injector constructor for a DEForm operator ID.

    ``layers`` uses 1-based block indices ``1..L``.
    ``severity`` is recorded for the caller and has no effect, since the
    parameter value already encodes the severity.
    """
    op_id = operator_id.upper()
    if op_id not in OPERATORS:
        raise KeyError(f"Unknown DEForm operator id: {operator_id!r}")
    for layer in layers:
        if int(layer) < 1:
            raise ValueError(f"layer indices start at 1, got {layer}")

    value = _default_param_value(op_id, param_value)
    attrs = {"operator_id": op_id, "target_layers": tuple(int(x) for x in layers),
             "param_value": value}
    if op_id in _RUNTIME_OPS:
        base: type[FaultInjector] = _RUNTIME_OPS[op_id]
    elif op_id in _STATIC_MUTATORS:
        base = _NamedParameterFault
        attrs["mutator"] = _STATIC_MUTATORS[op_id]
    elif op_id == "QFG":
        base = _RequiresGradFault
    elif op_id == "FCA":
        base = _ActivationFault
    elif op_id == "NCE":
        base = _LayerNormEpsilonFault
    elif op_id in _DYNAMIC_OPS:
        base = _ForwardFault
    else:
        raise KeyError(f"No injector implementation registered for {op_id}")
    return type(f"{op_id}Injector", (base,), attrs)


def get_expected_parameter_names(model: nn.Module, injector: FaultInjector) -> list[str]:
    """Return static parameter names expected to change for verifier use."""
    if hasattr(injector, "expected_parameter_names"):
        return list(injector.expected_parameter_names(model))  # type: ignore[attr-defined]
    return []


def get_expected_modules(model: nn.Module, injector: FaultInjector) -> list[nn.Module]:
    """Return the modules whose ``forward`` a dynamic fault wraps."""
    if isinstance(injector, DynamicFault):
        return injector.target_modules(model)
    if isinstance(injector, _ForwardWrapFault):
        return injector.modules_to_wrap(model)
    return []


def _default_param_value(op_id: str, explicit: Any | None) -> Any | None:
    if explicit is not None:
        return explicit
    grid = OPERATORS[op_id].param_grid
    return grid[0] if grid else None


# ── Unit resolution ──────────────────────────────────────────────────────
_Q_NAMES = ("query", "q_proj", "q_lin")
_K_NAMES = ("key", "k_proj", "k_lin")
_V_NAMES = ("value", "v_proj", "v_lin")
_FUSED_NAMES = ("c_attn", "qkv_proj", "Wqkv")
_HEAD_NAMES = ("lm_head", "classifier", "score", "output_projection")
_FFN_IN_SUFFIXES = (".intermediate.dense", ".ffn.lin1", ".mlp.c_fc", ".mlp.up_proj",
                    ".mlp.gate_proj", ".mlp.fc1", ".fc1")


def output_head(model: nn.Module) -> nn.Module | None:
    """Return the final projection that produces the logits."""
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        try:
            emb = getter()
        except Exception:  # pragma: no cover - model-specific getters
            emb = None
        if isinstance(emb, nn.Linear):
            return emb
    children = dict(model.named_children())
    for name in _HEAD_NAMES:
        mod = children.get(name)
        if isinstance(mod, nn.Linear):
            return mod
        if isinstance(mod, nn.Module) and isinstance(getattr(mod, "out_proj", None), nn.Linear):
            return mod.out_proj
    return None


def _param_names(model: nn.Module) -> dict[int, str]:
    return {id(p): n for n, p in model.named_parameters()}


def _is_conv1d(module: nn.Module) -> bool:
    return type(module).__name__ == "Conv1D"


def _head_size(model: nn.Module, attn: nn.Module) -> int:
    for attr in ("head_dim", "attention_head_size"):
        value = getattr(attn, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    cfg = getattr(model, "config", None)
    hidden = next((getattr(cfg, a) for a in ("hidden_size", "n_embd", "dim")
                   if isinstance(getattr(cfg, a, None), int)), None)
    heads = next((getattr(cfg, a) for a in ("num_attention_heads", "n_head", "n_heads")
                  if isinstance(getattr(cfg, a, None), int)), None)
    if hidden and heads:
        return hidden // heads
    raise ValueError("found no attention head size")


class _NamedParameterFault(StaticFault):
    """Static operators: mutate the parameters of one named unit at rest."""

    operator_id: str
    mutator: str
    target_layers: tuple[int, ...]
    param_value: Any | None

    # ── target resolution ────────────────────────────────────────────────
    def _targets(self, model: nn.Module) -> list[tuple[str, torch.nn.Parameter, dict]]:
        op = self.operator_id
        names = _param_names(model)
        out: list[tuple[str, torch.nn.Parameter, dict]] = []

        def add(p: Any, spec: dict) -> None:
            if isinstance(p, torch.nn.Parameter) and p.is_floating_point() \
                    and id(p) in names and all(id(q) != id(p) for _n, q, _s in out):
                out.append((names[id(p)], p, spec))

        if op in ("QZQ", "QZK", "QZV", "QTH"):
            role = {"QZQ": "q", "QZK": "k", "QZV": "v"}.get(op)
            for _name, attn in core_attention_modules(model, self.target_layers):
                children = dict(attn.named_children())
                fused = next((children[n] for n in _FUSED_NAMES if n in children), None)
                split = {r: next((children[n] for n in ns if n in children), None)
                         for r, ns in (("q", _Q_NAMES), ("k", _K_NAMES), ("v", _V_NAMES))}
                if op == "QTH":
                    d = _head_size(model, attn)
                    if fused is not None:
                        for leaf in ("weight", "bias"):
                            p = getattr(fused, leaf, None)
                            if torch.is_tensor(p):
                                axis = p.ndim - 1 if (_is_conv1d(fused) or p.ndim == 1) else 0
                                add(p, {"axis": axis, "head": d, "chunks": 3})
                    for r in ("q", "k", "v"):
                        mod = split[r]
                        if mod is None:
                            continue
                        for leaf in ("weight", "bias"):
                            p = getattr(mod, leaf, None)
                            if torch.is_tensor(p):
                                axis = p.ndim - 1 if _is_conv1d(mod) else 0
                                add(p, {"axis": axis, "head": d, "chunks": 1})
                    continue
                if split[role] is not None:
                    add(getattr(split[role], "weight", None), {})
                elif fused is not None:
                    w = getattr(fused, "weight", None)
                    if torch.is_tensor(w):
                        add(w, {"chunk": "qkv".index(role),
                                "axis": w.ndim - 1 if _is_conv1d(fused) else 0})
        elif op in ("ETZ", "ESW", "EZD"):
            getter = getattr(model, "get_input_embeddings", None)
            emb = getter() if callable(getter) else None
            if not isinstance(emb, nn.Embedding):
                emb = next((m for n, m in model.named_modules()
                            if isinstance(m, nn.Embedding)
                            and n.rsplit(".", 1)[-1] in ("word_embeddings", "wte",
                                                         "embed_tokens", "tok_embeddings")),
                           None)
            if emb is not None:
                add(emb.weight, {"axis": 1 if op == "EZD" else 0})
        elif op == "ESS":
            for name, module in model.named_modules():
                leaf = name.rsplit(".", 1)[-1].lower()
                if isinstance(module, nn.Embedding) and ("token_type" in leaf or "segment" in leaf):
                    add(module.weight, {})
        elif op in ("FSW", "FWI"):
            for name, p in model.named_parameters():
                if is_ffn_weight(name) and matches_layer(name, self.target_layers):
                    add(p, {})
        elif op == "FDN":
            for name, module in model.named_modules():
                if not ("." + name).endswith(_FFN_IN_SUFFIXES) \
                        or not matches_layer(name, self.target_layers):
                    continue
                if any(t in "." + name for t in (".attention.", ".attn.", ".self_attn.")):
                    continue
                w = getattr(module, "weight", None)
                if not torch.is_tensor(w) or w.ndim != 2:
                    continue
                axis = 1 if _is_conv1d(module) else 0
                add(w, {"axis": axis})
                b = getattr(module, "bias", None)
                if torch.is_tensor(b):
                    add(b, {"axis": 0})
        elif op in ("NSG", "NZG", "NSB"):
            leaf_name = "bias" if op == "NSB" else "weight"
            for name, module in model.named_modules():
                kind = type(module).__name__.lower()
                if not (isinstance(module, nn.LayerNorm) or "norm" in kind):
                    continue
                if not matches_layer(name, self.target_layers):
                    continue
                add(getattr(module, leaf_name, None), {})
        elif op in ("OZR", "ORI"):
            head = output_head(model)
            if head is not None:
                add(head.weight, {"axis": 0, "role": "weight"})
                if op == "ORI" or torch.is_tensor(getattr(head, "bias", None)):
                    add(getattr(head, "bias", None), {"axis": 0, "role": "bias"})
        return out

    def expected_parameter_names(self, model: nn.Module) -> list[str]:
        return [name for name, _p, _s in self._targets(model)]

    def parameters_to_mutate(self, model: nn.Module) -> Iterable[torch.nn.Parameter]:
        targets = self._targets(model)
        if not targets:
            raise ValueError(f"{self.operator_id} found no compatible parameters")
        self._specs = {id(p): (name, spec) for name, p, spec in targets}
        return [p for _n, p, _s in targets]

    # ── mutation ─────────────────────────────────────────────────────────
    def _rows(self, n: int) -> list[int]:
        """Indices along the mutated axis for row and column mutators."""
        if self.operator_id == "OZR":
            choice = str(self.param_value or "rare")
            if choice == "rare":
                return [n - 1]
            if choice == "balanced":
                return list(range(0, n, 2))
            if choice == "all":
                return list(range(n))
            raise ValueError(f"unknown OZR classes setting {choice!r}")
        frac = float(self.param_value if self.param_value is not None else 0.1)
        if not 0.0 < frac <= 1.0:
            raise ValueError(f"{self.operator_id} fraction must lie in (0, 1], got {frac}")
        return list(range(max(1, min(n, int(round(n * frac))))))

    def mutated(self, t: torch.Tensor, spec: dict) -> torch.Tensor:
        """Return the mutated copy of ``t``. ``init`` draws random values."""
        out = t.detach().clone()
        m = self.mutator
        if m == "zero":
            if "chunk" in spec:
                out.chunk(3, dim=spec["axis"])[spec["chunk"]].zero_()
            else:
                out.zero_()
        elif m == "scale":
            out.mul_(float(self.param_value))
        elif m == "shift":
            out.add_(float(self.param_value))
        elif m in ("zero_rows", "zero_cols"):
            axis = spec.get("axis", 0 if m == "zero_rows" else out.ndim - 1)
            idx = torch.tensor(self._rows(out.shape[axis]), device=out.device)
            out.index_fill_(axis, idx, 0.0)
        elif m == "swap_rows":
            n = min(len(self._rows(out.shape[0])), out.shape[0] // 2)
            if n < 1:
                raise ValueError(f"{self.operator_id} needs at least two rows to swap")
            out[:n], out[n:2 * n] = t[n:2 * n].clone(), t[:n].clone()
        elif m == "tie_heads":
            out = self._tie(out, spec)
        elif m == "init":
            if spec.get("role") == "bias":
                out.zero_()
            else:
                _initialize(out, self.param_value)
        else:
            raise ValueError(f"Unsupported mutator {m!r}")
        return out

    def _tie(self, t: torch.Tensor, spec: dict) -> torch.Tensor:
        axis, d, chunks = spec["axis"], spec["head"], spec["chunks"]
        size = t.shape[axis]
        if size % (chunks * d):
            raise ValueError("QTH projection size is not a multiple of the head size")
        heads = size // (chunks * d)
        choice = str(self.param_value or "pair")
        tied = {"pair": [1], "half": list(range(1, heads // 2)),
                "all": list(range(1, heads))}.get(choice)
        if tied is None:
            raise ValueError(f"unknown QTH heads setting {choice!r}")
        tied = [h for h in tied if h < heads]
        if not tied:
            raise ValueError(f"QTH {choice!r} ties no head when there are {heads} heads")
        moved = t.movedim(axis, 0)
        for c in range(chunks):
            base = c * heads * d
            for h in tied:
                moved[base + h * d: base + (h + 1) * d] = moved[base: base + d]
        return moved.movedim(0, axis)

    def mutate_parameters(self, params: list[torch.nn.Parameter]) -> None:
        for p in params:
            _name, spec = self._specs[id(p)]
            p.copy_(self.mutated(p, spec))

    def expected_relative_change(self, name: str, before: torch.Tensor) -> float | None:
        """Relative change ``||theta' - theta|| / ||theta||`` the severity implies.

        Returns ``None`` for random re-initialization, whose magnitude the
        severity does not fix.
        """
        spec = getattr(self, "_specs_by_name", {}).get(name)
        if spec is None:
            return None
        ref = before.double().norm().item()
        if ref == 0.0:
            return None
        m = self.mutator
        if m == "init":
            return None
        if m == "scale":
            return abs(float(self.param_value) - 1.0)
        if m == "zero" and "chunk" not in spec:
            return 1.0
        if m == "shift":
            return abs(float(self.param_value)) * math.sqrt(before.numel()) / ref
        return (self.mutated(before, spec).double() - before.double()).norm().item() / ref

    def _apply(self, model: nn.Module) -> None:
        super()._apply(model)
        self._specs_by_name = {name: spec for name, spec in self._specs.values()}


class _RequiresGradFault(FaultInjector):
    """QFG: freeze the Q, K and V projection parameters."""
    operator_id: str
    target_layers: tuple[int, ...]

    def __init__(self, model: nn.Module):
        super().__init__(model)
        self._backups: list[tuple[torch.nn.Parameter, bool]] = []

    def _apply(self, model: nn.Module) -> None:
        seen: set[int] = set()
        for _name, attn in core_attention_modules(model, self.target_layers):
            for child_name, child in attn.named_children():
                if child_name not in _Q_NAMES + _K_NAMES + _V_NAMES + _FUSED_NAMES:
                    continue
                for p in child.parameters():
                    if id(p) not in seen and p.requires_grad:
                        seen.add(id(p))
                        self._backups.append((p, p.requires_grad))
                        p.requires_grad_(False)
        if not self._backups:
            raise ValueError("QFG found no trainable QKV parameters")

    def _undo(self, model: nn.Module) -> None:
        for p, flag in self._backups:
            p.requires_grad_(flag)
        self._backups.clear()


_ACT_ATTRS = ("intermediate_act_fn", "activation", "act", "act_fn")


class _ActivationFault(FaultInjector):
    """FCA: replace the FFN activation of the selected blocks."""
    operator_id: str
    target_layers: tuple[int, ...]
    param_value: Any | None

    def __init__(self, model: nn.Module):
        super().__init__(model)
        self._backups: list[tuple[nn.Module, str, Any]] = []

    def _apply(self, model: nn.Module) -> None:
        replacement = _activation_module(self.param_value)
        probe = torch.linspace(-4.0, 4.0, 101)
        slots: list[tuple[nn.Module, str, Any]] = []
        for _bname, block in transformer_blocks(model, self.target_layers):
            for name, module in block.named_modules():
                if any(t in "." + name + "." for t in (".attention.", ".attn.", ".self_attn.")):
                    continue
                # The activation is held by the block or by an FFN module
                # that owns a projection, never by the activation module.
                owns_projection = any(isinstance(c, nn.Linear) or _is_conv1d(c)
                                      for c in module.children())
                if module is not block and not owns_projection:
                    continue
                for attr in _ACT_ATTRS:
                    fn = getattr(module, attr, None)
                    if callable(fn) and not isinstance(fn, type):
                        slots.append((module, attr, fn))
        if not slots:
            raise ValueError("FCA found no FFN activation")
        with torch.no_grad():
            same = all(torch.allclose(fn(probe), replacement(probe), atol=1e-6)
                       for _m, _a, fn in slots)
        if same:
            raise ValueError(f"FCA {self.param_value!r} equals the model's own activation")
        for module, attr, fn in slots:
            self._backups.append((module, attr, fn))
            setattr(module, attr, replacement)

    def _undo(self, model: nn.Module) -> None:
        for module, attr, original in self._backups:
            setattr(module, attr, original)
        self._backups.clear()


class _LayerNormEpsilonFault(FaultInjector):
    """NCE: replace the stability constant of the selected norm layers."""
    operator_id: str
    target_layers: tuple[int, ...]
    param_value: Any | None

    def __init__(self, model: nn.Module):
        super().__init__(model)
        self._backups: list[tuple[nn.Module, str, float]] = []

    def _apply(self, model: nn.Module) -> None:
        value = float(self.param_value if self.param_value is not None else 1e-4)
        if value <= 0:
            raise ValueError("NCE needs a positive epsilon")
        for name, module in model.named_modules():
            if not matches_layer(name, self.target_layers):
                continue
            # LayerNorm keeps ``eps``. RMSNorm in Llama-style models keeps
            # ``variance_epsilon``.
            for attr in ("eps", "variance_epsilon"):
                eps = getattr(module, attr, None)
                if isinstance(eps, (float, int)) and not isinstance(eps, bool):
                    if float(eps) != value:
                        self._backups.append((module, attr, float(eps)))
                        setattr(module, attr, value)
                    break
        if not self._backups:
            raise ValueError("NCE found no norm layer with a different epsilon")

    def _undo(self, model: nn.Module) -> None:
        for module, attr, eps in self._backups:
            setattr(module, attr, eps)
        self._backups.clear()


class _ForwardFault(DynamicFault):
    """Masking faults (MZM, MIM, MRM), logit scaling (OSL) and KV-cache
    faults (CST, CDU, COB, CTR, CLK).

    Masking faults wrap the core attention modules. OSL wraps the output
    head. Cache faults wrap the model forward, which receives the whole
    cache object once per decoding step.
    """
    operator_id: str
    target_layers: tuple[int, ...]
    param_value: Any | None

    def __init__(self, model: nn.Module):
        super().__init__(model)
        # CLK stash: holds the most recent cache seen on a forward so a
        # later cache-less forward leaks it back in.
        self._cache_stash: Any = None
        # CLK only leaks when the stash fits the next request. Past the
        # model's position limit the forward would crash on the position
        # embedding lookup instead of producing a wrong answer.
        cfg = getattr(model, "config", None)
        self._max_positions: int | None = None
        for attr in ("max_position_embeddings", "n_positions"):
            limit = getattr(cfg, attr, None)
            if isinstance(limit, int) and limit > 0:
                self._max_positions = limit
                break

    def target_modules(self, model: nn.Module) -> list[nn.Module]:
        op = self.operator_id
        if op in _MASK_OPS:
            mods = [m for _n, m in core_attention_modules(model, self.target_layers)]
        elif op == "OSL":
            head = output_head(model)
            mods = [head] if head is not None else []
        else:
            accepts = cache_kwarg_name(model) in _signature_params(model)
            mods = [model] if accepts else []
        if not mods:
            raise ValueError(f"{op} found no compatible modules")
        return mods

    def make_faulty_forward(self,
                            module: nn.Module,
                            original_forward: Callable[..., Any]) -> Callable[..., Any]:
        cache_kwarg = cache_kwarg_name(original_forward)

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            self._cache_kwarg = cache_kwarg
            if self.operator_id in _MASK_OPS:
                args, kwargs = self._mutate_mask_call(module, original_forward, args, kwargs)
            elif self.operator_id in _CACHE_OPS:
                kwargs = self._mutate_cache_inputs(dict(kwargs))
            out = original_forward(*args, **kwargs)
            return self._mutate_output(out)
        return _wrapped

    def _mutate_mask_call(self, module: nn.Module, original: Callable[..., Any],
                          args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        bound = _bind(original, args, kwargs)
        if bound is None:
            raise RuntimeError(f"{self.operator_id} could not read the attention call")
        key = next((k for k in ("attention_mask", "mask") if k in bound.signature.parameters),
                   None)
        if key is None:
            raise RuntimeError(f"{self.operator_id} found no mask argument")
        hidden = next((bound.arguments[k] for k in ("hidden_states", "query")
                       if torch.is_tensor(bound.arguments.get(k))), None)
        bound.arguments[key] = _mutate_mask(self.operator_id, bound.arguments.get(key),
                                            self.param_value, hidden, _head_count(module))
        return bound.args, bound.kwargs

    def _mutate_cache_inputs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Apply CST/CDU/COB/CTR/CLK to the model-forward kwargs.

        CTR, COB, CST and CDU mutate the incoming cache when present.
        CLK injects the stashed cache when the caller did not
        pass one, which is the cross-request reuse the operator describes.
        """
        op = self.operator_id
        cache_key = _find_cache_key(kwargs)

        if op == "CLK":
            if cache_key is None and self._cache_stash is not None \
                    and self._stash_fits(kwargs):
                kwargs[getattr(self, "_cache_kwarg", "past_key_values")] = self._cache_stash
                kwargs["use_cache"] = True
                # Force position_ids to the leaked offset so HF treats
                # the new tokens as continuation rather than a restart.
                offset = _cache_seq_length(self._cache_stash)
                input_ids = kwargs.get("input_ids")
                if offset and torch.is_tensor(input_ids) and input_ids.dim() == 2:
                    seq = input_ids.size(1)
                    kwargs["position_ids"] = torch.arange(
                        offset, offset + seq, device=input_ids.device, dtype=torch.long
                    ).unsqueeze(0).expand(input_ids.size(0), -1)
            return kwargs

        if cache_key is None:
            return kwargs
        cache = kwargs[cache_key]
        if op == "CTR":
            length = int(self.param_value) if self.param_value is not None else 32
            past = _cache_seq_length(cache)
            kwargs[cache_key] = _truncate_cache(cache, length)
            # The cache keeps its interface: the 2-D padding mask is cut to
            # the retained positions plus the new tokens, so every layer and
            # the mask agree on the key length.
            mask = kwargs.get("attention_mask")
            keep = min(max(0, length), past)
            if torch.is_tensor(mask) and mask.dim() == 2 and keep < past:
                new = mask.shape[1] - past
                if new > 0:
                    kwargs["attention_mask"] = mask[:, past - keep:]
        elif op == "CDU":
            # Withhold the K, V written at the previous decoding step, so
            # attention and prediction read cache states that lag the
            # current step.
            kwargs[cache_key] = _desync_cache(cache)
        elif op == "COB":
            shift = int(self.param_value) if self.param_value is not None else 1
            kwargs[cache_key] = _shift_cache(cache, shift)
        elif op == "CST":
            scope = str(self.param_value) if self.param_value is not None else "first"
            kwargs[cache_key] = _stale_cache(cache, scope)
        return kwargs

    def _stash_fits(self, kwargs: dict[str, Any]) -> bool:
        """Return True when the CLK stash can be replayed into this call.

        The leak needs the same batch size as the stashed request, and
        the stashed length plus the new tokens must stay within the
        model's position limit. Otherwise the call runs without the leak.
        """
        tokens = kwargs.get("input_ids")
        if not torch.is_tensor(tokens) or tokens.dim() != 2:
            tokens = kwargs.get("inputs_embeds")
        if not torch.is_tensor(tokens) or tokens.dim() < 2:
            return True
        batch, seq = int(tokens.shape[0]), int(tokens.shape[1])
        for _idx, k, _v in _iter_cache_layers(self._cache_stash):
            if torch.is_tensor(k) and k.dim() >= 3 and int(k.shape[0]) != batch:
                return False
            break
        if self._max_positions is not None \
                and _cache_seq_length(self._cache_stash) + seq > self._max_positions:
            return False
        return True

    def _mutate_output(self, out: Any) -> Any:
        op = self.operator_id
        if op == "OSL":
            factor = float(self.param_value if self.param_value is not None else 1.5)
            return out * factor
        if op == "CLK":
            # Stash this run's cache so a later request reads it. The
            # reference is kept without a copy, as in a cross-request bug
            # where two requests share one live cache object.
            past_kv = output_cache(out)
            if past_kv is not None:
                self._cache_stash = past_kv
        return out


def _signature_params(module: nn.Module) -> set[str]:
    import inspect
    try:
        return set(inspect.signature(type(module).forward).parameters)
    except (TypeError, ValueError):
        return set()


def _head_count(module: nn.Module) -> int | None:
    for attr in ("num_heads", "num_attention_heads", "n_heads", "n_head"):
        value = getattr(module, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    cfg = getattr(module, "config", None)
    for attr in ("num_attention_heads", "n_head", "n_heads"):
        value = getattr(cfg, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return None


def _initialize(param: torch.Tensor, scheme: Any | None) -> None:
    name = str(scheme or "uniform").lower()
    if name in {"zeros", "zero"}:
        param.zero_()
    elif name in {"constant_one", "ones", "one"}:
        param.fill_(1.0)
    elif name == "kaiming":
        nn.init.kaiming_uniform_(param)
    elif name == "xavier":
        nn.init.xavier_uniform_(param)
    elif name == "uniform":
        nn.init.uniform_(param, -0.02, 0.02)
    else:
        raise ValueError(f"unknown initialization scheme {scheme!r}")


def _activation_module(name: Any | None) -> nn.Module:
    key = str(name or "relu").lower()
    table = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
    if key not in table:
        raise ValueError(f"unknown activation {name!r}")
    return table[key]()


def _mutate_mask(op: str, mask: Any, value: Any | None,
                 hidden: torch.Tensor | None, heads: int | None) -> Any:
    """Return the faulty attention mask for MZM, MIM or MRM.

    Masks are additive (0 keeps a key, a large negative value drops it)
    or boolean (True keeps a key). A missing mask keeps every key.
    """
    if op == "MZM":
        if mask is None:
            return None
        if mask.dtype == torch.bool:
            return torch.ones_like(mask)
        return torch.zeros_like(mask)
    if op == "MIM":
        if mask is None:
            if hidden is None:
                raise RuntimeError("MIM found neither a mask nor the hidden states")
            b, q = hidden.shape[0], hidden.shape[1]
            neg = torch.finfo(hidden.dtype).min
            return torch.full((b, 1, q, q), neg, dtype=hidden.dtype, device=hidden.device)
        if mask.dtype == torch.bool:
            return ~mask
        neg = torch.finfo(mask.dtype).min
        kept = mask > neg / 2
        return torch.where(kept, torch.full_like(mask, neg), torch.zeros_like(mask))
    if op == "MRM":
        if mask is None or mask.dim() != 4 or mask.shape[0] < 2:
            return mask  # a single sequence has no batch or head order to misalign
        axis = str(value or "batch")
        if axis == "batch":
            return torch.roll(mask, shifts=1, dims=0).contiguous()
        if axis == "head":
            if heads is None:
                raise RuntimeError("MRM head found no head count")
            b, _h, q, k = mask.shape
            full = mask.expand(b, heads, q, k)
            return full.reshape(heads, b, q, k).permute(1, 0, 2, 3).contiguous()
        raise ValueError(f"unknown MRM axis {axis!r}")
    raise ValueError(f"{op} is not a masking operator")


# ── Cache mutation helpers (CST / CDU / COB / CTR / CLK) ─────────────────
_CACHE_KWARG_NAMES = ("cache", "past_key_values", "past_key_value", "layer_past",
                      "past_kv", "kv_cache")


def _find_cache_key(kwargs: dict[str, Any]) -> str | None:
    for name in _CACHE_KWARG_NAMES:
        if name in kwargs and kwargs[name] is not None:
            return name
    return None


def _iter_cache_layers(cache: Any):
    """Yield ``(idx, key_tensor, value_tensor)`` triples for each layer.

    Supports three HF cache shapes:
      * ``DynamicCache`` with per-layer ``DynamicLayer`` objects
        exposing ``.keys`` / ``.values`` under ``cache.layers``.
      * ``DynamicCache`` exposing parallel ``key_cache`` /
        ``value_cache`` lists.
      * Tuple-of-tuples ``((k0, v0), (k1, v1), ...)``.
    """
    if hasattr(cache, "layers") and hasattr(cache.layers, "__iter__"):
        for i, layer in enumerate(cache.layers):
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if torch.is_tensor(k) and torch.is_tensor(v):
                yield i, k, v
        return
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        keys = list(cache.key_cache)
        values = list(cache.value_cache)
        for i, (k, v) in enumerate(zip(keys, values)):
            yield i, k, v
        return
    if isinstance(cache, (list, tuple)) and cache:
        first = cache[0]
        if isinstance(first, (list, tuple)) and len(first) >= 2 \
                and isinstance(first[0], torch.Tensor):
            for i, layer in enumerate(cache):
                yield i, layer[0], layer[1]


def _set_cache_layer(cache: Any, idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
    """In-place replace layer ``idx``'s K/V tensors inside ``cache``."""
    if hasattr(cache, "layers") and hasattr(cache.layers, "__iter__"):
        try:
            layer = cache.layers[idx]
        except (IndexError, KeyError, TypeError):
            return
        try:
            layer.keys = k
            layer.values = v
        except AttributeError:
            pass
        return
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        if idx < len(cache.key_cache):
            cache.key_cache[idx] = k
        if idx < len(cache.value_cache):
            cache.value_cache[idx] = v
        return
    if isinstance(cache, list) and idx < len(cache):
        cache[idx] = (k, v)
    # Tuples are immutable. The caller rebuilds the cache via _rebuild_cache.


def _rebuild_cache(cache: Any, layers: list[tuple[torch.Tensor, torch.Tensor]]) -> Any:
    """Return a cache object of the same shape as ``cache`` with new layers."""
    if hasattr(cache, "layers") and hasattr(cache.layers, "__iter__"):
        return cache
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return cache
    if isinstance(cache, tuple):
        return tuple(layers)
    if isinstance(cache, list):
        return list(layers)
    return cache


def _cache_seq_length(cache: Any) -> int:
    """Return the K/V sequence length of the first usable layer (0 if empty)."""
    for _idx, k, _v in _iter_cache_layers(cache):
        if torch.is_tensor(k) and k.dim() >= 3:
            return int(k.shape[-2])
    return 0


def _truncate_cache(cache: Any, length: int) -> Any:
    """CTR: keep only the last ``length`` cached positions per layer."""
    length = max(0, int(length))
    new_layers: list[tuple[torch.Tensor, torch.Tensor]] = []
    for idx, k, v in _iter_cache_layers(cache):
        if torch.is_tensor(k) and torch.is_tensor(v) and k.dim() >= 3:
            seq = k.shape[-2]
            keep = min(length, seq)
            k_new = k[..., -keep:, :] if keep > 0 else k[..., :0, :]
            v_new = v[..., -keep:, :] if keep > 0 else v[..., :0, :]
        else:
            k_new, v_new = k, v
        _set_cache_layer(cache, idx, k_new, v_new)
        new_layers.append((k_new, v_new))
    return _rebuild_cache(cache, new_layers)


def _shift_cache(cache: Any, shift: int) -> Any:
    """COB: misalign K/V along the sequence axis by ``shift`` positions.

    A positive ``shift`` pushes the cached rows forward and zero-fills
    the leading rows, so reads land ``shift`` positions past the true
    entry. A negative ``shift`` pulls the rows back and zero-fills the
    tail. Shapes are preserved.
    """
    shift = int(shift)
    if shift == 0:
        return cache
    new_layers: list[tuple[torch.Tensor, torch.Tensor]] = []
    for idx, k, v in _iter_cache_layers(cache):
        if torch.is_tensor(k) and torch.is_tensor(v) and k.dim() >= 3:
            k_new = _shift_along_seq(k, shift)
            v_new = _shift_along_seq(v, shift)
        else:
            k_new, v_new = k, v
        _set_cache_layer(cache, idx, k_new, v_new)
        new_layers.append((k_new, v_new))
    return _rebuild_cache(cache, new_layers)


def _shift_along_seq(t: torch.Tensor, shift: int) -> torch.Tensor:
    """Shift a (..., seq, head_dim) tensor by ``shift`` along the seq axis.

    Positions vacated by the shift are filled with zeros. The output
    keeps the same shape as the input.
    """
    if shift == 0 or t.shape[-2] == 0:
        return t.clone()
    seq = t.shape[-2]
    out = torch.zeros_like(t)
    if shift > 0:
        keep = max(0, seq - shift)
        if keep > 0:
            out[..., shift:shift + keep, :] = t[..., :keep, :]
    else:
        s = -shift
        keep = max(0, seq - s)
        if keep > 0:
            out[..., :keep, :] = t[..., s:s + keep, :]
    return out


def _desync_cache(cache: Any) -> Any:
    """CDU: withhold the most recently written K/V from every cache layer.

    The newest cache slot keeps its position but holds zeros, as when an
    update never lands in a preallocated cache. Attention and prediction
    then read cache states that are out of step with the decoded tokens,
    and every cache tensor keeps its shape.
    """
    new_layers: list[tuple[torch.Tensor, torch.Tensor]] = []
    for idx, k, v in _iter_cache_layers(cache):
        if torch.is_tensor(k) and torch.is_tensor(v) and k.dim() >= 3 and k.shape[-2] >= 1:
            k_new, v_new = k.clone(), v.clone()
            k_new[..., -1, :] = 0
            v_new[..., -1, :] = 0
        else:
            k_new, v_new = k, v
        _set_cache_layer(cache, idx, k_new, v_new)
        new_layers.append((k_new, v_new))
    return _rebuild_cache(cache, new_layers)


def _cst_layer_indices(scope: str, n_layers: int) -> set[int]:
    """Pick which cache layers CST makes stale."""
    s = (scope or "first").strip().lower()
    if n_layers <= 0:
        return set()
    if s == "first":
        return {0}
    if s == "half":
        return set(range(max(1, (n_layers + 1) // 2)))
    if s == "all":
        return set(range(n_layers))
    raise ValueError(f"unknown CST layer subset {scope!r}")


def _stale_cache(cache: Any, scope: str) -> Any:
    """CST: selected layers read a stale but shape-compatible K/V state.

    In each selected layer the newest cache slot repeats the entry before
    it, so the layer attends as if the most recent token had not been
    written yet while its cache keeps the expected shape. A layer that
    holds a single position has no earlier state and stays unchanged.
    """
    layer_pairs = list(_iter_cache_layers(cache))
    targets = _cst_layer_indices(scope, len(layer_pairs))

    new_layers: list[tuple[torch.Tensor, torch.Tensor]] = []
    for idx, k, v in layer_pairs:
        if idx in targets and torch.is_tensor(k) and torch.is_tensor(v) \
                and k.dim() >= 3 and k.shape[-2] >= 2:
            k_new, v_new = k.clone(), v.clone()
            k_new[..., -1, :] = k[..., -2, :]
            v_new[..., -1, :] = v[..., -2, :]
        else:
            k_new, v_new = k, v
        _set_cache_layer(cache, idx, k_new, v_new)
        new_layers.append((k_new, v_new))
    return _rebuild_cache(cache, new_layers)
