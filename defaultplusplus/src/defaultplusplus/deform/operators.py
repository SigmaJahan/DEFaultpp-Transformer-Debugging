"""Mutation-operator catalog for DEForm.

Each operator targets one transformer component and one fault root cause.
Three-letter IDs encode the component and the action; the first letter
identifies the component:

    E = Embedding   M = Masking         Q = QKV projection
    S = Score       P = Positional      K = Kernel
    V = Variant     C = KV cache        F = FFN
    N = LayerNorm   R = Residual        O = Output

The ``search_type`` field describes how DEForm searches the operator's
parameter space when generating mutants:

    B   the operator has no parameter and applies one fixed change
        (e.g. ``MZM`` zeroes the attention mask). It yields exactly one
        configuration.
    EU  the operator takes a numeric parameter. DEForm runs it once at
        each value of its grid. The grid holds the low, medium and high
        severity values in that order (e.g. ``ETZ`` zeroes 10%, 30% or
        50% of the token embedding rows).
    EL  the operator takes a categorical choice. DEForm runs it once at
        each item of its fixed set, so every listed item is reachable
        (e.g. ``FCA`` replaces the activation with each of ReLU, GELU,
        Tanh and Sigmoid). Items are listed from the weakest to the
        strongest intensity, and the severity label of each item follows
        from its position (see ``benchmark.config_grid``).

``layered`` records whether the operator acts inside transformer blocks.
Only layered operators take a layer set ``l`` from {1, ..., L}. The other
operators act on a model-level unit (embeddings, positional encoding,
output head, attention backend, gradient clipping, KV cache) and run with
the empty layer set.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Tuple


class OperatorSearchType(str, Enum):
    """How DEForm chooses parameter values for an operator."""
    BINARY = "B"          # operator has no parameter
    NUMERIC_GRID = "EU"   # operator takes a numeric parameter from a grid
    CATEGORICAL = "EL"    # operator takes a choice from a fixed set


class OperatorComponent(str, Enum):
    """Transformer component each operator targets."""
    EMBEDDING = "embedding"
    MASKING = "masking"
    QKV = "qkv"
    SCORE = "score"
    POSITIONAL = "positional"
    KERNEL = "kernel"
    VARIANT = "variant"
    KV_CACHE = "kv_cache"
    FFN = "ffn"
    LAYERNORM = "layernorm"
    RESIDUAL = "residual"
    OUTPUT = "output"


@dataclass(frozen=True)
class Operator:
    """One mutation operator.

    Attributes:
        op_id:        three-letter ID (uppercase).
        component:    transformer component being mutated.
        root_cause:   short standardized name of the fault root cause;
                      this becomes the level-3 label of any mutant
                      produced by this operator.
        action:       human-readable description of what the operator does.
        search_type:  how DEForm searches the operator's parameter space.
        param_name:   name of the parameter searched over (or None for B).
        param_grid:   numeric grid or categorical choice list. Used only
                      for EU / EL operators.
        scope:        "encoder", "decoder", or "both".
        layered:      True when the operator acts on blocks selected by
                      the layer set of a configuration.
    """
    op_id: str
    component: OperatorComponent
    root_cause: str
    action: str
    search_type: OperatorSearchType
    param_name: str | None = None
    param_grid: Tuple[float, ...] | Tuple[str, ...] = ()
    scope: str = "both"
    layered: bool = True


# ─────────────────────────────────────────────────────────────────────────
# Attention-internal operators
# ─────────────────────────────────────────────────────────────────────────
_ATTN_OPS: list[Operator] = [
    # Masking
    Operator("MZM", OperatorComponent.MASKING, "mask_application",
             "Zero the attention mask, keeping the original mask shape.",
             OperatorSearchType.BINARY),
    Operator("MIM", OperatorComponent.MASKING, "mask_application",
             "Invert mask semantics while preserving mask shape and dtype.",
             OperatorSearchType.BINARY),
    Operator("MRM", OperatorComponent.MASKING, "mask_generation",
             "Reshape the mask incorrectly along a broadcast-compatible axis.",
             OperatorSearchType.CATEGORICAL,
             param_name="axis", param_grid=("batch", "head")),
    Operator("MCB", OperatorComponent.MASKING, "dynamic_mask",
             "Causal-mask break: unmask a fraction of future keys "
             "(decoder-only causal violation).",
             OperatorSearchType.NUMERIC_GRID,
             param_name="visibility", param_grid=(0.1, 0.3, 0.5),
             scope="decoder"),

    # QKV projection
    Operator("QZQ", OperatorComponent.QKV, "parameter_initialization",
             "Zero the existing query projection weights.",
             OperatorSearchType.BINARY),
    Operator("QZK", OperatorComponent.QKV, "parameter_initialization",
             "Zero the existing key projection weights.",
             OperatorSearchType.BINARY),
    Operator("QZV", OperatorComponent.QKV, "parameter_initialization",
             "Zero the existing value projection weights.",
             OperatorSearchType.BINARY),
    Operator("QSW", OperatorComponent.QKV, "head_interaction",
             "Swap the outputs of compatible query and key projections "
             "during the forward pass.",
             OperatorSearchType.BINARY),
    Operator("QTH", OperatorComponent.QKV, "head_interaction",
             "Tie a subset of attention heads to the first head while "
             "preserving projection dimensionality.",
             OperatorSearchType.CATEGORICAL,
             param_name="heads", param_grid=("pair", "half", "all")),
    Operator("QFG", OperatorComponent.QKV, "dynamic_parameter_registration",
             "Freeze QKV gradients while preserving the forward path.",
             OperatorSearchType.BINARY),
    Operator("QHD", OperatorComponent.QKV, "dimension",
             "Repartition the head dimensions into an alternative "
             "(heads, d_head) factorization with heads * d_head = d_model.",
             OperatorSearchType.CATEGORICAL,
             param_name="split", param_grid=("half_heads", "double_heads", "single_head")),

    # Score
    Operator("SDS", OperatorComponent.SCORE, "normalization",
             "Drop the 1/sqrt(d_k) score scaling.",
             OperatorSearchType.BINARY),
    Operator("SPD", OperatorComponent.SCORE, "implementation",
             "Apply dropout to the score tensor before softmax.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="p", param_grid=(0.1, 0.3, 0.5)),
    Operator("SUC", OperatorComponent.SCORE, "precision_handling",
             "Cast score computation to fp16 unsafely.",
             OperatorSearchType.BINARY),

    # Positional
    Operator("POE", OperatorComponent.POSITIONAL, "indexing",
             "Omit positional embeddings while preserving hidden-state shape.",
             OperatorSearchType.BINARY, layered=False),
    Operator("PSI", OperatorComponent.POSITIONAL, "relative_position",
             "Shift position indices by Delta within the supported range.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="delta", param_grid=(1, 2, 4), layered=False),
    Operator("PTL", OperatorComponent.POSITIONAL, "interpolation",
             "Truncate positional support to a smaller maximum length.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="cutoff", param_grid=(48, 32, 16), layered=False),

    # Kernel
    Operator("KSB", OperatorComponent.KERNEL, "silent_fallback",
             "Force a valid non-optimized attention backend.",
             OperatorSearchType.BINARY, layered=False),
    Operator("KMD", OperatorComponent.KERNEL, "feature_constraints",
             "Mismatched dropout probabilities: the configuration states "
             "p_cfg while the attention kernel applies p_kern.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="p_cfg,p_kern",
             param_grid=((0.1, 0.2), (0.1, 0.3), (0.1, 0.5))),
    Operator("KFT", OperatorComponent.KERNEL, "hardware_incompatibility",
             "Trigger a valid fallback path via dtype or layout mismatch.",
             OperatorSearchType.CATEGORICAL,
             param_name="trigger", param_grid=("dtype", "layout")),
    Operator("KRP", OperatorComponent.KERNEL, "numerical_precision",
             "Reduced-precision accumulation mode for the attention kernel; "
             "configurations producing non-finite traces are discarded.",
             OperatorSearchType.CATEGORICAL,
             param_name="precision", param_grid=("tf32", "fp16", "bf16")),
    Operator("KMC", OperatorComponent.KERNEL, "kernel_memory",
             "Force the attention kernel onto a reduced-memory chunked "
             "execution path; configurations producing non-finite traces "
             "are discarded.",
             OperatorSearchType.BINARY, layered=False),

    # Variant
    Operator("VSH", OperatorComponent.VARIANT, "variant_configuration",
             "Route, tie, or mask heads so only one effective head remains.",
             OperatorSearchType.BINARY),
    Operator("VEC", OperatorComponent.VARIANT, "dynamic_dispatch",
             "Apply a broadcast-compatible causal mask in an encoder layer.",
             OperatorSearchType.BINARY,
             scope="encoder"),

    # KV cache (decoder only)
    Operator("CST", OperatorComponent.KV_CACHE, "cache_invalidation",
             "Stale cache: a subset of layers reads the previous step's "
             "shape-compatible K, V instead of the current ones.",
             OperatorSearchType.CATEGORICAL,
             param_name="layers", param_grid=("first", "half", "all"),
             scope="decoder", layered=False),
    Operator("CDU", OperatorComponent.KV_CACHE, "update_synchronization",
             "Desynchronized cache update: withhold the current step's freshly "
             "computed K, V from the cache so attention and prediction read "
             "desynchronized cached states.",
             OperatorSearchType.BINARY,
             scope="decoder", layered=False),
    Operator("COB", OperatorComponent.KV_CACHE, "cache_position",
             "Off-by-one indexing into the cache.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="shift", param_grid=(1, 2, 4),
             scope="decoder", layered=False),
    Operator("CTR", OperatorComponent.KV_CACHE, "memory_layout",
             "Truncate the cache to a smaller retained length.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="length", param_grid=(32, 16, 8),
             scope="decoder", layered=False),
    Operator("CLK", OperatorComponent.KV_CACHE, "distributed_synchronization",
             "Cross-request leak: reuse cached states across requests.",
             OperatorSearchType.BINARY,
             scope="decoder", layered=False),
]


# ─────────────────────────────────────────────────────────────────────────
# Architecture-level operators
# ─────────────────────────────────────────────────────────────────────────
_ARCH_OPS: list[Operator] = [
    # Embedding
    Operator("ETZ", OperatorComponent.EMBEDDING, "input_initialization",
             "Zero a configurable percentage of the token embedding rows.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="percentage", param_grid=(0.1, 0.3, 0.5), layered=False),
    Operator("ESW", OperatorComponent.EMBEDDING, "input_type",
             "Swap a configurable percentage of token embedding pairs.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="percentage", param_grid=(0.1, 0.3, 0.5), layered=False),
    Operator("ESS", OperatorComponent.EMBEDDING, "input_type",
             "Scale segment / type embeddings by a multiplicative factor.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="factor", param_grid=(1.5, 2.0, 5.0), layered=False),
    Operator("EZD", OperatorComponent.EMBEDDING, "input_dimension",
             "Zero a contiguous block of embedding feature dimensions while "
             "preserving the embedding tensor shape.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="fraction", param_grid=(0.1, 0.3, 0.5), layered=False),

    # FFN
    Operator("FSW", OperatorComponent.FFN, "weight_scaling",
             "Scale W1, W2 of the FFN by a multiplicative factor.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="factor", param_grid=(1.5, 2.0, 5.0)),
    Operator("FDN", OperatorComponent.FFN, "neuron_dropout",
             "Permanently drop a fraction of hidden FFN neurons.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="percentage", param_grid=(0.1, 0.3, 0.5)),
    Operator("FCA", OperatorComponent.FFN, "activation_function",
             "Replace the activation function.",
             OperatorSearchType.CATEGORICAL,
             param_name="activation",
             param_grid=("ReLU", "GELU", "Tanh", "Sigmoid")),
    Operator("FRG", OperatorComponent.FFN, "regularization",
             "Replace the weight-decay (L2) coefficient of the FFN weights.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="scheme", param_grid=(1e-3, 1e-2, 1e-1)),
    Operator("FWI", OperatorComponent.FFN, "weight_initialization",
             "Replace the weight initializer for W1, W2.",
             OperatorSearchType.CATEGORICAL,
             param_name="init", param_grid=("uniform", "zeros", "constant_one")),

    # LayerNorm
    Operator("NSG", OperatorComponent.LAYERNORM, "scale_parameter",
             "Scale the LayerNorm gamma parameter by a multiplicative factor.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="factor", param_grid=(1.5, 2.0, 5.0)),
    Operator("NZG", OperatorComponent.LAYERNORM, "scale_parameter",
             "Zero the LayerNorm gamma parameter while preserving shape.",
             OperatorSearchType.BINARY),
    Operator("NSB", OperatorComponent.LAYERNORM, "bias_parameter",
             "Add an additive shift to the LayerNorm beta parameter.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="shift", param_grid=(0.5, 1.0, 2.0)),
    Operator("NCE", OperatorComponent.LAYERNORM, "stability_parameter",
             "Replace the LayerNorm epsilon stability term.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="value", param_grid=(1e-4, 1e-2, 1e0)),
    Operator("NWD", OperatorComponent.LAYERNORM, "regularization",
             "Apply weight decay to the LayerNorm gamma, beta parameters, "
             "which are normally excluded from decay.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="coefficient", param_grid=(1e-2, 1e-1, 1.0)),

    # Residual
    Operator("RRS", OperatorComponent.RESIDUAL, "skip_connection",
             "Zero / bypass the residual branch while preserving sublayer "
             "output shape.",
             OperatorSearchType.BINARY),
    Operator("RSR", OperatorComponent.RESIDUAL, "residual_scaling",
             "Multiplicative scale on the residual path.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="factor", param_grid=(1.5, 2.0, 5.0)),
    Operator("RIN", OperatorComponent.RESIDUAL, "residual_path",
             "Inject Gaussian noise of a given std into the residual path.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="sigma", param_grid=(0.01, 0.1, 1.0)),
    Operator("RGC", OperatorComponent.RESIDUAL, "gradient_clipping",
             "Replace the global max-norm gradient clip threshold.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="value", param_grid=(0.5, 0.1, 0.01), layered=False),
    Operator("RDR", OperatorComponent.RESIDUAL, "dropout_rate",
             "Change the residual-branch dropout probability.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="p", param_grid=(0.2, 0.3, 0.5)),

    # Output
    Operator("OSL", OperatorComponent.OUTPUT, "output_scaling",
             "Multiplicative scale on output logits.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="factor", param_grid=(1.5, 2.0, 5.0), layered=False),
    Operator("OZR", OperatorComponent.OUTPUT, "output_dimension",
             "Zero a subset of output rows for selected classes.",
             OperatorSearchType.CATEGORICAL,
             param_name="classes", param_grid=("rare", "balanced", "all"),
             layered=False),
    Operator("ORI", OperatorComponent.OUTPUT, "output_type",
             "Reinitialize the output projection.",
             OperatorSearchType.CATEGORICAL,
             param_name="init", param_grid=("xavier", "kaiming", "zeros"),
             layered=False),
    Operator("OOD", OperatorComponent.OUTPUT, "output_dimension",
             "Change the output dimension by dim_delta units; retained only "
             "when compatible with the task loss.",
             OperatorSearchType.NUMERIC_GRID,
             param_name="dim_delta", param_grid=(1, 2, -1), layered=False),
]


OPERATORS: dict[str, Operator] = {op.op_id: op for op in _ATTN_OPS + _ARCH_OPS}


def list_operators(scope: str | None = None) -> list[Operator]:
    """Return all operators, optionally filtered by scope.

    Args:
        scope: ``"encoder"`` keeps operators whose scope is ``"encoder"``
               or ``"both"``; ``"decoder"`` keeps ``"decoder"`` or
               ``"both"``; ``None`` returns the full catalog.
    """
    if scope is None:
        return list(OPERATORS.values())
    if scope not in ("encoder", "decoder"):
        raise ValueError(f"scope must be 'encoder', 'decoder', or None; got {scope!r}")
    return [op for op in OPERATORS.values() if op.scope in (scope, "both")]


def operators_for_component(component: OperatorComponent,
                            scope: str | None = None) -> list[Operator]:
    """Return operators that target the given component (optionally scoped)."""
    return [op for op in list_operators(scope=scope) if op.component == component]


# Categories that exist only in decoder architectures. KV Cache is the
# single decoder-only fault category. Every other category applies to
# both encoders and decoders. Individual operators may still be scoped
# (e.g. MCB realizes the masking "dynamic mask" root cause on decoders
# and VEC realizes the variant "dynamic dispatch" root cause on
# encoders), but the root cause itself belongs to its category's label
# space in both architectures.
DECODER_ONLY_COMPONENTS = frozenset({OperatorComponent.KV_CACHE})


def root_cause_label_space(arch: str | None = None) -> dict[OperatorComponent, list[str]]:
    """Return the Level-3 root-cause label space per fault category.

    The label space is category-based, not operator-scope-based. A
    category present in ``arch`` contributes all of its distinct root
    causes, even when a particular root cause is realized by a
    scope-specific operator. KV Cache is the only decoder-only category.

    Args:
        arch: ``"encoder"`` excludes decoder-only categories;
              ``"decoder"`` (or ``None``) includes every category.

    Returns:
        Mapping from each included :class:`OperatorComponent` to the
        sorted list of its root-cause names. Encoders yield 40 root
        causes across 11 categories; decoders yield 45 across 12.
    """
    space: dict[OperatorComponent, list[str]] = {}
    for op in OPERATORS.values():
        if arch == "encoder" and op.component in DECODER_ONLY_COMPONENTS:
            continue
        space.setdefault(op.component, [])
        if op.root_cause not in space[op.component]:
            space[op.component].append(op.root_cause)
    return {comp: sorted(rcs) for comp, rcs in space.items()}
