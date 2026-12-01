from .issue_23349_jax_seq_lengths import CASE as ISSUE_23349
from .issue_103082_sdpa_causal_lneqs import CASE as ISSUE_103082
from .issue_19045_bert_relative_cache import CASE as ISSUE_19045
from .issue_17886_t5_prune_relative_bias import CASE as ISSUE_17886
from .issue_6_qkv_projection_loader import CASE as ISSUE_6
from .issue_20_sparse_cache_logits import CASE as ISSUE_20
from .issue_37574_swa_cache_roll import CASE as ISSUE_37574
from .issue_36096_flex_attention_weights import CASE as ISSUE_36096
from .issue_116333_kernel_stride_check import CASE as ISSUE_116333
from .issue_35896_qwen2_window_layers import CASE as ISSUE_35896
from .issue_11903_diffusers_qkv_fusion import CASE as ISSUE_11903

CASES = [
    ISSUE_23349,
    ISSUE_103082,
    ISSUE_19045,
    ISSUE_17886,
    ISSUE_6,
    ISSUE_20,
    ISSUE_37574,
    ISSUE_36096,
    ISSUE_116333,
    ISSUE_35896,
    ISSUE_11903,
]
