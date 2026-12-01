"""Configuration dataclasses for DEFault++."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ExtractionConfig:
    """Configuration for feature extraction."""

    # Gradient thresholds
    grad_vanish_threshold: float = 1e-4
    grad_explode_threshold: float = 100.0
    grad_activity_threshold: float = 1e-6

    # Attention
    attention_leak_threshold: float = 1e-6
    # Examples per step used for the attention effective rank, which
    # needs one SVD per head and example.
    attention_rank_max_examples: int = 4
    # Equal-width confidence bins for the validation calibration error.
    ece_num_bins: int = 15

    # Token cap for FFN output and post-norm statistics
    ffn_probe_tokens: int = 256

    # Rolling window (in steps) for gradient variance, gradient noise
    # scale and gradient norm volatility
    gradient_window: int = 20

    # Positional sensitivity probe: two extra no-grad forwards per step
    # on a slice of the batch.
    positional_probe_batch_size: int = 8
    positional_probe_max_seq_len: int = 128
    positional_probe_seed: int = 0

    # KV-cache probe (decoder only). Each sampled position costs three
    # extra no-grad forwards on a slice of the batch. The default runs
    # the probe on every step. Raise the interval to reduce overhead.
    cache_probe_interval: int = 1
    cache_probe_positions: int = 3
    cache_probe_max_seq_len: int = 64
    cache_probe_batch_size: int = 2

    # Sampled attention probe. Off by default, so attention metrics come
    # from the ``outputs`` passed to ``FeatureExtractor.step`` on every
    # step, as in the benchmark. Requesting ``output_attentions`` on every
    # training step forces eager attention and stores (seq x seq) matrices
    # for every layer, which does not fit large models or long contexts.
    # With the probe on, train with fused attention and no attention
    # outputs. Every ``attention_probe_interval`` steps the extractor runs
    # one extra no-grad forward on the first ``attention_probe_batch_size``
    # rows, cut to ``attention_probe_max_seq_len`` tokens, with eager
    # attention, and computes the attention metrics from that forward.
    # Attention features then cover the sampled steps only.
    attention_probe: bool = False
    # Full-capture mode reads ``outputs.attentions``, which fused kernels
    # (``sdpa``, flash attention) do not return. transformers 5.x loads
    # models with ``sdpa`` by default, so when the probe is off the
    # extractor switches the model to eager attention on construction
    # and logs the switch. Set False to keep the model's attention
    # implementation. Attention metrics are then missing unless the model
    # already runs eager attention.
    force_eager_attention: bool = True
    attention_probe_interval: int = 10
    attention_probe_batch_size: int = 2
    attention_probe_max_seq_len: int = 128

    # Token cap for the residual cosine similarity and CKA layer similarity
    representation_tokens: int = 256

    # Special token IDs (auto-detected from tokenizer if None)
    pad_token_id: Optional[int] = None
    cls_token_id: Optional[int] = None
    sep_token_id: Optional[int] = None
    bos_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None
