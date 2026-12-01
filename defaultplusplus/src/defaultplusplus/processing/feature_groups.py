"""Feature-group decomposition for DEFault++ diagnosis.

Each diagnostic feature column is mapped to one of 12 (encoder) or 13
(decoder) feature groups. Groups split into two roles:

  Structural groups: each maps to a transformer subsystem and receives
  message-passing edges from connected groups in the Fault Propagation
  Graph (FPG).

    attention        attention masking, weights, output
    score            pre-softmax attention score
    ffn_output       feed-forward output norm
    layernorm        LayerNorm scale parameter and post-norm distribution
    residual_stream  residual cosine similarity
    qkv_alignment    Q-K, Q-V, K-V cosine similarity
    embedding        embedding norm and token-level variance
    positional       positional sensitivity
    output           prediction confidence, output entropy, margin
    cache            KV cache hidden similarity / distribution divergence
                     (decoder only)

  Non-structural groups: model-wide context with no neighbor aggregation
  in the FPG (self-loop only). They still pass through the same encoder
  and projection.

    representation_drift  cross-layer CKA similarity
    training_dynamics     loss trajectory, gradient norm volatility, step
                          time, peak memory, and the global gradient
                          metrics
    validation_perf       task accuracy / perplexity, calibration error

Component-level gradient/update statistics (gradient norm, update ratio,
update activity) are routed to the structural group of the originating
component rather than to a separate gradient group: gradient metrics about
attention parameters land in `attention`, gradient metrics about FFN
parameters land in `ffn_output`, and so on.
"""
import re

# Group names exposed to the encoder, classifier, and explanation code.
STRUCTURAL_GROUPS = [
    "attention",
    "score",
    "ffn_output",
    "layernorm",
    "residual_stream",
    "qkv_alignment",
    "embedding",
    "positional",
    "output",
    "cache",            # decoder only
]

NON_STRUCTURAL_GROUPS = [
    "representation_drift",
    "training_dynamics",
    "validation_perf",
]

SUBSYSTEM_GROUPS = STRUCTURAL_GROUPS + NON_STRUCTURAL_GROUPS

# Component-level gradient/update metrics: the component name (attn, ffn, etc.)
# follows the metric-type prefix. These are appended to the structural
# group of the originating component rather than collected in
# training_dynamics, so each structural group's embedding sees the gradient
# behavior of its own parameters.
_COMPONENT_MAP = {
    "attn": "attention",
    "ffn": "ffn_output",
    "layernorm": "layernorm",
    "qkv": "qkv_alignment",
    "emb": "embedding",
}

_COMPONENT_RE = re.compile(
    r"(?:grad_norm|update_ratio|update_active)_(attn|ffn|layernorm|qkv|emb)"
)

# Token-based rules for mapping feature column names to feature groups.
# Order matters: first match wins. Uses substring matching on the
# lowercased column name. Every token occurs in a column of
# ``schema_columns("encoder")`` or ``schema_columns("decoder")``.
_TOKEN_RULES = [
    # Pre-softmax attention scores: must come before 'attention' rules.
    (["score_mean", "pre_softmax_score"], "score"),
    # Attention mechanism: masking, weights, output.
    (["attention_entropy", "attention_weight", "attention_cross",
      "attention_mass", "head_similarity", "head_util",
      "mass_pad", "cross_example"], "attention"),
    # QKV alignment: pairwise cosine similarities of Q, K, V projections.
    (["qk_cos", "qv_cos", "kv_cos", "qkv_"], "qkv_alignment"),
    # Positional encoding effects.
    (["positional"], "positional"),
    # FFN output norm.
    (["ffn_out", "ffn_"], "ffn_output"),
    # LayerNorm scale parameter and post-norm distribution.
    (["ln_gamma", "ln_post", "layernorm", "ln_"], "layernorm"),
    # Residual stream cosine similarity.
    (["res_cos"], "residual_stream"),
    # Representation group (CKA layer similarity).
    (["cka_"], "representation_drift"),
    # Embedding norm and variance.
    (["embedding"], "embedding"),
    # KV cache diagnostics (decoder only).
    (["cache_"], "cache"),
    # Output head: prediction confidence, output entropy, margin.
    (["logit_conf", "logit_entropy", "logit_margin"], "output"),
    # Validation performance: task accuracy / perplexity / calibration error.
    (["ece", "primary_metric"], "validation_perf"),
    # Training dynamics: loss trajectory, gradient norm volatility, step time,
    # peak memory, and global gradient stats. Per-step training loss
    # belongs here (not validation_perf).
    (["loss", "step_time", "peak_mem",
      "grad_norm", "grad_noise", "grad_zero",
      "gradient_variance", "gradient_vanish", "gradient_explode",
      "update_ratio", "update_active"],
     "training_dynamics"),
]

# Metadata columns (not feature groups)
_STRUCTURAL_PREFIXES = ["arch_", "layer_idx", "severity_"]


def _extract_component(clean: str) -> str | None:
    """Extract transformer component from gradient/update metric names.

    Routes grad_norm_attn -> attention, update_ratio_ffn -> ffn_output, etc.
    Returns None for the global gradient metrics and other names.
    """
    m = _COMPONENT_RE.match(clean)
    if m:
        return _COMPONENT_MAP[m.group(1)]
    return None


def assign_feature_to_group(feature_name: str) -> str | None:
    """Map a single feature column name to its feature group.

    Returns None for structural/metadata columns that are not features.
    """
    fname = feature_name.lower()

    for prefix in _STRUCTURAL_PREFIXES:
        if fname.startswith(prefix):
            return None

    clean = fname

    # Component-level gradient/update metrics: route by component
    component = _extract_component(clean)
    if component is not None:
        return component

    # Match against token rules (substring matching)
    for tokens, group in _TOKEN_RULES:
        for token in tokens:
            if token in clean:
                return group

    return "training_dynamics"


def build_group_indices(feature_names: list[str]) -> dict[str, list[int]]:
    """Build a mapping from feature group name to column indices.

    Returns dict: group_name -> list of column indices into the feature array.
    Only includes groups that have at least one feature.
    """
    group_indices: dict[str, list[int]] = {}

    for idx, name in enumerate(feature_names):
        group = assign_feature_to_group(name)
        if group is None:
            continue
        if group not in group_indices:
            group_indices[group] = []
        group_indices[group].append(idx)

    return group_indices


def get_group_sizes(feature_names: list[str]) -> dict[str, int]:
    """Get the number of features in each feature group."""
    indices = build_group_indices(feature_names)
    return {g: len(idxs) for g, idxs in indices.items()}
