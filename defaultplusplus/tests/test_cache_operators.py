"""Tests for the five KV-cache operators: CST, CDU, COB, CTR, CLK.

Each operator should:
  * mutate the cache visibly during a cached forward pass,
  * leave the model parameters untouched (no static side-effect),
  * restore the original ``forward`` after exit.

We verify both via the ``cache_nll_divergence`` probe (end-to-end
measurement) and via direct inspection of the cache tensors.
"""
from __future__ import annotations

import pytest
import torch


def _build_tiny_gpt2():
    pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = "hf-internal-testing/tiny-random-GPT2LMHeadModel"
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name)
    model.eval()
    return model, tok


def _encoded(tok, max_length: int = 16):
    text = ["the quick brown fox jumps over the lazy dog"] * 2
    return tok(text, padding=True, truncation=True, return_tensors="pt",
               max_length=max_length)


def _clean_baseline(model, enc) -> float:
    from defaultplusplus.config import ExtractionConfig
    from defaultplusplus.extraction.inspector import ModelInspector
    from defaultplusplus.extraction.metrics.cache import CacheMetrics

    inspector = ModelInspector(model)
    metrics = CacheMetrics(inspector, ExtractionConfig())
    return metrics._compute_cache_nll_divergence(
        model=model, input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
    )


def _faulty_divergence(model, enc, op_id: str, **kwargs) -> float:
    from defaultplusplus.config import ExtractionConfig
    from defaultplusplus.extraction.inspector import ModelInspector
    from defaultplusplus.extraction.metrics.cache import CacheMetrics
    from defaultplusplus.deform import get_injector

    inspector = ModelInspector(model)
    metrics = CacheMetrics(inspector, ExtractionConfig())
    cls = get_injector(op_id, **kwargs)
    with cls(model):
        return metrics._compute_cache_nll_divergence(
            model=model, input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
        )


# ─────────────────────────────────────────────────────────────────────────
# CTR: truncate cache
# ─────────────────────────────────────────────────────────────────────────
def test_ctr_moves_cache_nll_divergence() -> None:
    model, tok = _build_tiny_gpt2()
    enc = _encoded(tok)

    clean = _clean_baseline(model, enc)
    faulty = _faulty_divergence(model, enc, "CTR", param_value=4)

    assert clean < 1e-9
    assert faulty > 100 * max(clean, 1e-12), \
        f"CTR should move divergence; got clean={clean!r} faulty={faulty!r}"


def test_ctr_truncates_cache_in_place() -> None:
    """Direct check: after CTR runs, the cache shrinks to ``length`` rows."""
    from defaultplusplus.deform.operator_impls.registry import (
        _iter_cache_layers, _truncate_cache,
    )

    model, tok = _build_tiny_gpt2()
    enc = _encoded(tok)
    with torch.no_grad():
        warm = model(input_ids=enc["input_ids"][:, :8], use_cache=True)
    cache = warm.past_key_values

    _truncate_cache(cache, 3)
    seqs = [k.shape[-2] for _, k, _ in _iter_cache_layers(cache)]
    assert seqs and all(s == 3 for s in seqs), seqs


# ─────────────────────────────────────────────────────────────────────────
# COB: off-by-one cache index
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("shift", [1, 2, 4])
def test_cob_moves_cache_nll_divergence(shift: int) -> None:
    model, tok = _build_tiny_gpt2()
    enc = _encoded(tok)

    clean = _clean_baseline(model, enc)
    faulty = _faulty_divergence(model, enc, "COB", param_value=shift)

    assert clean < 1e-9
    assert faulty > 100 * max(clean, 1e-12), \
        f"COB(shift={shift}) should move divergence; clean={clean!r} faulty={faulty!r}"


def test_cob_zeros_vacated_position() -> None:
    """COB shift=-1 must zero out the last cache position after the shift."""
    from defaultplusplus.deform.operator_impls.registry import (
        _iter_cache_layers, _shift_cache,
    )

    model, tok = _build_tiny_gpt2()
    enc = _encoded(tok)
    with torch.no_grad():
        warm = model(input_ids=enc["input_ids"][:, :6], use_cache=True)
    cache = warm.past_key_values

    _shift_cache(cache, -1)
    for _, k, v in _iter_cache_layers(cache):
        # After shift=-1 the trailing row is zero-padded.
        assert torch.allclose(k[..., -1, :], torch.zeros_like(k[..., -1, :]))
        assert torch.allclose(v[..., -1, :], torch.zeros_like(v[..., -1, :]))


# ─────────────────────────────────────────────────────────────────────────
# CST: stale (one-step-old) cache
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("scope", ["first", "half", "all"])
def test_cst_moves_cache_nll_divergence(scope: str) -> None:
    model, tok = _build_tiny_gpt2()
    enc = _encoded(tok)

    clean = _clean_baseline(model, enc)
    faulty = _faulty_divergence(model, enc, "CST", param_value=scope)

    assert clean < 1e-9
    assert faulty > 100 * max(clean, 1e-12), \
        f"CST(scope={scope}) should move divergence; clean={clean!r} faulty={faulty!r}"


def test_cst_makes_only_the_targeted_layer_stale() -> None:
    """CST scope='first' repeats the previous entry in layer 0 only and
    keeps every cache tensor's shape."""
    from defaultplusplus.deform.operator_impls.registry import (
        _iter_cache_layers, _stale_cache,
    )

    model, tok = _build_tiny_gpt2()
    enc = _encoded(tok)
    with torch.no_grad():
        warm = model(input_ids=enc["input_ids"][:, :8], use_cache=True)
    cache = warm.past_key_values

    before = [(k.clone(), v.clone()) for _, k, v in _iter_cache_layers(cache)]
    _stale_cache(cache, "first")
    after = [(k, v) for _, k, v in _iter_cache_layers(cache)]
    assert [k.shape for k, _ in after] == [k.shape for k, _ in before]
    k0, v0 = after[0]
    assert torch.equal(k0[..., -1, :], before[0][0][..., -2, :])
    assert torch.equal(v0[..., -1, :], before[0][1][..., -2, :])
    assert torch.equal(k0[..., :-1, :], before[0][0][..., :-1, :])
    for (k, v), (kb, vb) in zip(after[1:], before[1:]):
        assert torch.equal(k, kb) and torch.equal(v, vb)


# ─────────────────────────────────────────────────────────────────────────
# CDU: desynchronized cache update
# ─────────────────────────────────────────────────────────────────────────
def test_cdu_moves_cache_nll_divergence() -> None:
    model, tok = _build_tiny_gpt2()
    enc = _encoded(tok)

    clean = _clean_baseline(model, enc)
    faulty = _faulty_divergence(model, enc, "CDU")

    assert clean < 1e-9
    assert faulty > 100 * max(clean, 1e-12), \
        f"CDU should move divergence; clean={clean!r} faulty={faulty!r}"


def test_cdu_withholds_the_newest_entry_and_keeps_shapes() -> None:
    from defaultplusplus.deform.operator_impls.registry import (
        _desync_cache, _iter_cache_layers,
    )

    model, tok = _build_tiny_gpt2()
    enc = _encoded(tok)
    with torch.no_grad():
        warm = model(input_ids=enc["input_ids"][:, :6], use_cache=True)
    cache = warm.past_key_values
    shapes = [k.shape for _, k, _ in _iter_cache_layers(cache)]
    _desync_cache(cache)
    for (_, k, v), shape in zip(_iter_cache_layers(cache), shapes):
        assert k.shape == shape
        assert torch.count_nonzero(k[..., -1, :]) == 0
        assert torch.count_nonzero(v[..., -1, :]) == 0


# ─────────────────────────────────────────────────────────────────────────
# CLK: cross-request cache leak
# ─────────────────────────────────────────────────────────────────────────
def test_clk_moves_cache_nll_divergence() -> None:
    model, tok = _build_tiny_gpt2()
    enc = _encoded(tok)

    clean = _clean_baseline(model, enc)
    faulty = _faulty_divergence(model, enc, "CLK")

    assert clean < 1e-9
    # CLK is the most disruptive cache fault, so the divergence clears
    # the noise floor by many orders of magnitude.
    assert faulty > 1e-4, f"CLK should leak measurably; got {faulty!r}"


def test_clk_stashes_and_replays_cache_reference() -> None:
    """After a forward, CLK should hold a cache stash. A subsequent
    cache-less call must receive the stashed cache as its cache argument."""
    from defaultplusplus.deform import get_injector

    model, tok = _build_tiny_gpt2()
    enc = _encoded(tok)
    inj = get_injector("CLK")(model)

    captured_kwargs = []
    with inj:
        # Drive one forward to populate the stash.
        with torch.no_grad():
            model(input_ids=enc["input_ids"][:, :4], use_cache=True)
        assert inj._cache_stash is not None, "stash should be populated"

        # Patch the wrapper to spy on what it forwards downstream.
        original_mutate_cache = type(inj)._mutate_cache_inputs

        def _spy(self, kwargs):
            out = original_mutate_cache(self, kwargs)
            captured_kwargs.append(dict(out))
            return out
        type(inj)._mutate_cache_inputs = _spy
        try:
            with torch.no_grad():
                model(input_ids=enc["input_ids"][:, :4], use_cache=True)
        finally:
            type(inj)._mutate_cache_inputs = original_mutate_cache

    from defaultplusplus._cache_compat import cache_kwarg_name

    assert captured_kwargs, "wrapper should have been invoked"
    leaked = captured_kwargs[-1]
    name = cache_kwarg_name(model)  # "cache" on transformers 5.x
    assert name in leaked
    assert leaked[name] is not None


# ─────────────────────────────────────────────────────────────────────────
# Restoration: every cache op must leave model.forward unchanged on exit.
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("op_id, kwargs", [
    ("CTR", {"param_value": 4}),
    ("COB", {"param_value": 1}),
    ("CST", {"param_value": "all"}),
    ("CDU", {}),
    ("CLK", {}),
])
def test_cache_operator_restores_forward(op_id: str, kwargs: dict) -> None:
    """The injector must rebind ``model.forward`` on enter and restore it on exit.

    Bound methods are recreated on every attribute access, so we compare
    via :func:`_callable_identity`, the same helper the structural
    verifier uses.
    """
    from defaultplusplus.deform import get_injector
    from defaultplusplus.deform.validation import _callable_identity

    model, _ = _build_tiny_gpt2()
    before = _callable_identity(model.forward)
    with get_injector(op_id, **kwargs)(model):
        assert _callable_identity(model.forward) != before, \
            f"{op_id} did not rebind model.forward inside the context"
    assert _callable_identity(model.forward) == before, \
        f"{op_id} did not restore model.forward on exit"


# ── CLK when the leaked cache does not fit the next request ───────────────
def _small_gpt2(n_positions: int = 128):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=100, n_positions=n_positions,
                                  n_embd=32, n_layer=2, n_head=4)
    return transformers.GPT2LMHeadModel(cfg).eval()


def test_clk_skips_leak_on_batch_size_change() -> None:
    from defaultplusplus.deform import get_injector

    model = _small_gpt2()
    second = torch.randint(0, 100, (1, 4))
    with torch.no_grad():
        clean = model(input_ids=second).logits
        with get_injector("CLK")(model):
            model(input_ids=torch.randint(0, 100, (2, 4)), use_cache=True)
            out = model(input_ids=second, use_cache=True).logits
    assert out.shape == clean.shape
    assert torch.allclose(out, clean, atol=1e-5)


def test_clk_skips_leak_past_position_limit() -> None:
    from defaultplusplus.deform import get_injector

    model = _small_gpt2(n_positions=128)
    with torch.no_grad(), get_injector("CLK")(model):
        model(input_ids=torch.randint(0, 100, (1, 80)), use_cache=True)
        out = model(input_ids=torch.randint(0, 100, (1, 77)), use_cache=True)
    assert out.logits.shape == (1, 77, 100)


def test_clk_still_leaks_when_the_stash_fits() -> None:
    from defaultplusplus.deform import get_injector

    model = _small_gpt2()
    second = torch.randint(0, 100, (1, 4))
    with torch.no_grad():
        clean = model(input_ids=second).logits
        with get_injector("CLK")(model):
            model(input_ids=torch.randint(0, 100, (1, 4)), use_cache=True)
            leaked = model(input_ids=second, use_cache=True).logits
    assert not torch.allclose(leaked, clean, atol=1e-4)


# ── MRM in multi-token cached decoding ────────────────────────────────────
def _small_llama():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=100, hidden_size=32,
                                   intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2,
                                   max_position_embeddings=128)
    return transformers.LlamaForCausalLM(cfg).eval()


def _cached_continuation(model, ids, mask):
    prefix = model(input_ids=ids[:, :7], attention_mask=mask[:, :7], use_cache=True)
    return model(input_ids=ids[:, 7:], attention_mask=mask,
                 past_key_values=prefix.past_key_values, use_cache=True).logits


@pytest.mark.parametrize("axis", ["batch", "head"])
@pytest.mark.parametrize("build", [_small_gpt2, _small_llama], ids=["gpt2", "llama"])
def test_mrm_multi_token_cached_decoding(build, axis: str) -> None:
    """MRM misaligns the mask along the batch or the head axis. The two
    sequences carry different padding, so the misaligned mask differs
    from the correct one."""
    from defaultplusplus.deform import get_injector

    model = build()
    model.set_attn_implementation("eager")
    ids = torch.randint(0, 100, (2, 10))
    mask = torch.ones(2, 10, dtype=torch.long)
    mask[1, :3] = 0  # left padding on the second sequence
    with torch.no_grad():
        clean = _cached_continuation(model, ids, mask)
        with get_injector("MRM", param_value=axis)(model):
            faulty = _cached_continuation(model, ids, mask)
    assert faulty.shape == clean.shape == (2, 3, 100)
    assert not torch.allclose(faulty, clean, atol=1e-5)
