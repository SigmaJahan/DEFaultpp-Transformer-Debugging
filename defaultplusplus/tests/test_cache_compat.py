"""Cache code uses ``cache`` on new transformers and ``past_key_values`` on old.

transformers 5.x renamed the forward argument and output field to
``cache`` and removes ``past_key_values`` in 5.40.
"""
from __future__ import annotations

import warnings
from types import SimpleNamespace

import pytest
import torch

from defaultplusplus._cache_compat import (
    accepts_cache, cache_kwarg_name, output_cache,
)


def test_name_follows_the_forward_signature() -> None:
    def new_forward(input_ids=None, cache=None, use_cache=None):
        return None

    def old_forward(input_ids=None, past_key_values=None, use_cache=None):
        return None

    def no_cache(input_ids=None):
        return None

    assert cache_kwarg_name(new_forward) == "cache"
    assert cache_kwarg_name(old_forward) == "past_key_values"
    assert accepts_cache(new_forward) and accepts_cache(old_forward)
    assert accepts_cache(no_cache) is False


def test_module_signature_survives_a_wrapped_forward() -> None:
    class Model(torch.nn.Module):
        def forward(self, input_ids=None, cache=None, use_cache=None):
            return None

    model = Model()
    model.forward = lambda *args, **kwargs: None  # what fault injectors do
    assert cache_kwarg_name(model) == "cache"


def test_output_cache_reads_either_field() -> None:
    assert output_cache(SimpleNamespace(cache="new")) == "new"
    assert output_cache(SimpleNamespace(past_key_values="old")) == "old"
    assert output_cache({"cache": None, "past_key_values": "old"}) == "old"
    assert output_cache(None) is None


@pytest.mark.parametrize("op_id", ["CST", "CDU", "COB", "CTR", "CLK"])
def test_cache_operators_avoid_the_deprecated_argument(op_id: str) -> None:
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers.PreTrainedModel, "set_attn_implementation"):
        # Before 4.48 there is no ``cache`` argument to prefer, and CLK
        # already fails there (test_clk_moves_cache_nll_divergence).
        pytest.skip("checks the transformers >= 4.48 cache argument")
    from defaultplusplus.config import ExtractionConfig
    from defaultplusplus.deform import get_injector
    from defaultplusplus.extraction.inspector import ModelInspector
    from defaultplusplus.extraction.metrics.cache import CacheMetrics

    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=100, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=37, max_position_embeddings=64,
    )
    model = transformers.LlamaForCausalLM(cfg).eval()
    metrics = CacheMetrics(ModelInspector(model), ExtractionConfig())
    ids = torch.randint(3, 100, (2, 12))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with get_injector(op_id)(model):
            div = metrics._compute_cache_nll_divergence(
                model=model, input_ids=ids, attention_mask=torch.ones_like(ids),
            )

    assert div is not None and div > 0.0
    deprecated = [w for w in caught if "past_key_values" in str(w.message)]
    assert not deprecated, deprecated[0].message
