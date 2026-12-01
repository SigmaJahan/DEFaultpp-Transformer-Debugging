"""Every DEForm operator plants a fault on at least one supported model.

For each operator we enter the injector on small config-built BERT,
DistilBERT, GPT-2 and Llama models and compare one eval forward, one
training step's gradients and the cached-decoding divergence with the
clean model. The models run eager attention, as the benchmark CLI loads
them. An operator passes when at least one of the three changes on at
least one model, every model it entered is restored exactly on exit,
and every model it skips reports the operator as not applicable with a
``ValueError``.
"""
from __future__ import annotations

import copy

import pytest
import torch

transformers = pytest.importorskip("transformers")

from defaultplusplus.deform import get_injector  # noqa: E402
from defaultplusplus.deform.operators import OPERATORS  # noqa: E402

# PTL and CTR act on positions beyond a cutoff. The benchmark grid targets
# 64-token inputs, so the 16-token input here needs shorter cutoffs.
_PARAMS = {
    "PTL": 4,
    "CTR": 4,
}
# Backend switches: KSB needs an optimized backend to fall back from and
# KMC runs a chunked kernel that matches eager values up to rounding.
# Both are checked separately below.
_BACKEND_ONLY = {"KSB", "KMC"}
# transformers < 4.48 has no ``module.scaling`` and no runtime backend
# switch, so these operators report "not applicable" there.
_NEW_ATTENTION_API = hasattr(transformers.PreTrainedModel, "set_attn_implementation")
# CLK also fails on transformers < 4.48 before this change
# (test_cache_operators.py::test_clk_moves_cache_nll_divergence).
_NEEDS_NEW_API = {"SDS", "KSB", "KMC", "CLK"}

_SMALL = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
              intermediate_size=37, vocab_size=100, max_position_embeddings=64)


def _eager(models):
    for model, _arch in models.values():
        if hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation("eager")
        else:
            model.config._attn_implementation = "eager"
    return models


def _models():
    t = transformers
    torch.manual_seed(0)
    return _eager({
        "bert": (t.BertForSequenceClassification(t.BertConfig(**_SMALL, num_labels=2)), "encoder"),
        "distilbert": (t.DistilBertForSequenceClassification(t.DistilBertConfig(
            vocab_size=100, dim=32, n_layers=2, n_heads=4, hidden_dim=37,
            max_position_embeddings=64)), "encoder"),
        "gpt2": (t.GPT2LMHeadModel(t.GPT2Config(
            vocab_size=100, n_embd=32, n_layer=2, n_head=4, n_positions=64)), "decoder"),
        "llama": (t.LlamaForCausalLM(t.LlamaConfig(
            vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, intermediate_size=37, max_position_embeddings=64)), "decoder"),
    })


_IDS = torch.randint(3, 100, (4, 16), generator=torch.Generator().manual_seed(2))
_MASK = torch.ones_like(_IDS)
_MASK[:2, -4:] = 0  # padded rows, so a mask tensor reaches attention


def _observe(model, arch):
    model.eval()
    with torch.no_grad():
        logits = model(input_ids=_IDS, attention_mask=_MASK).logits.clone()
    model.train()
    torch.manual_seed(5)
    labels = _IDS if arch == "decoder" else torch.zeros(4, dtype=torch.long)
    model(input_ids=_IDS, attention_mask=_MASK, labels=labels).loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    cache = None
    if arch == "decoder":
        from defaultplusplus.config import ExtractionConfig
        from defaultplusplus.extraction.inspector import ModelInspector
        from defaultplusplus.extraction.metrics.cache import CacheMetrics
        model.eval()
        probe = CacheMetrics(ModelInspector(model), ExtractionConfig())
        cache = probe._compute_cache_nll_divergence(
            model=model, input_ids=_IDS[:2, :12], attention_mask=torch.ones(2, 12, dtype=torch.long))
    return logits, grads, cache


def _differs(a, b) -> bool:
    la, ga, ca = a
    lb, gb, cb = b
    if la.shape != lb.shape or not torch.allclose(la, lb, atol=1e-6, rtol=0):
        return True
    if ga.keys() != gb.keys():
        return True
    if any(not torch.allclose(ga[k], gb[k], atol=1e-6, rtol=0) for k in ga):
        return True
    return ca is not None and cb is not None and abs(ca - cb) > 1e-9


@pytest.fixture(scope="module")
def baselines():
    models = _models()
    clean = {name: _observe(m, arch) for name, (m, arch) in models.items()}
    states = {name: copy.deepcopy(m.state_dict()) for name, (m, _) in models.items()}
    return models, clean, states


# SUC rounds the scores to fp16. The scores of these random-init models are
# so small that the rounding stays below the 1e-6 tolerance, so SUC is
# checked separately on a model with larger scores.
_LARGE_SCORES_ONLY = {"SUC"}
_CHECKED = sorted(set(OPERATORS) - _BACKEND_ONLY - _LARGE_SCORES_ONLY)


@pytest.mark.parametrize("op_id", _CHECKED)
def test_operator_changes_the_model(op_id: str, baselines) -> None:
    if op_id in _NEEDS_NEW_API and not _NEW_ATTENTION_API:
        pytest.skip(f"{op_id} needs transformers >= 4.48")
    models, clean, states = baselines
    scope = getattr(OPERATORS[op_id], "scope", None)
    kwargs = {"param_value": _PARAMS[op_id]} if op_id in _PARAMS else {}

    acted_on = []
    for name, (model, arch) in models.items():
        if scope in ("encoder", "decoder") and scope != arch:
            continue
        try:
            with get_injector(op_id, **kwargs)(model):
                faulty = _observe(model, arch)
        except ValueError:
            continue  # operator does not apply to this layout
        restored = model.state_dict()
        assert all(torch.equal(restored[k], states[name][k]) for k in restored), \
            f"{op_id} did not restore {name}"
        for module in model.modules():
            fwd = module.__dict__.get("forward")
            assert fwd is None or getattr(fwd, "__func__", None) is type(module).forward, \
                f"{op_id} left a wrapped forward on {name}.{type(module).__name__}"
        if _differs(faulty, clean[name]):
            acted_on.append(name)

    assert acted_on, f"{op_id} changed nothing on any supported model"


@pytest.mark.skipif(not _NEW_ATTENTION_API, reason="needs transformers >= 4.48")
def test_ksb_switches_to_eager_and_back() -> None:
    model, _ = _models()["llama"]
    model.set_attn_implementation("sdpa")
    with get_injector("KSB")(model):
        assert model.config._attn_implementation == "eager"
    assert model.config._attn_implementation == "sdpa"


def _no_dropout_pass(model, arch):
    """Logits and gradients with dropout off, so two kernels can be compared."""
    model.eval()
    labels = _IDS if arch == "decoder" else torch.zeros(4, dtype=torch.long)
    out = model(input_ids=_IDS, attention_mask=_MASK, labels=labels)
    out.loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return out.logits.detach(), grads


@pytest.mark.skipif(not _NEW_ATTENTION_API, reason="needs transformers >= 4.48")
@pytest.mark.parametrize("name", ["bert", "distilbert", "gpt2", "llama"])
def test_kmc_runs_the_chunked_kernel_and_restores(name: str) -> None:
    from defaultplusplus.deform.operator_impls import runtime_faults

    model, arch = _models()[name]
    before = model.config._attn_implementation
    clean_logits, clean_grads = _no_dropout_pass(model, arch)
    calls = []
    original = runtime_faults.chunked_attention_forward

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    runtime_faults.chunked_attention_forward = counting
    try:
        with get_injector("KMC")(model):
            assert model.config._attn_implementation == runtime_faults.CHUNKED_ATTENTION
            logits, grads = _no_dropout_pass(model, arch)
            model.train()
            model(input_ids=_IDS, attention_mask=_MASK)  # dropout path runs too
    finally:
        runtime_faults.chunked_attention_forward = original
    assert model.config._attn_implementation == before
    assert calls, "the chunked kernel never ran"
    # Same values as the default kernel, up to rounding.
    assert torch.allclose(logits, clean_logits, atol=1e-5)
    assert grads.keys() == clean_grads.keys()
    assert all(torch.allclose(grads[k], clean_grads[k], atol=1e-5) for k in grads)


@pytest.mark.parametrize("op_id, value", [("KMD", 0.1), ("RDR", 0.1), ("FRG", 0.0)])
def test_settings_that_change_nothing_are_refused(op_id: str, value: float) -> None:
    model, _ = _models()["bert"]  # attention and hidden dropout are both 0.1
    state = copy.deepcopy(model.state_dict())
    dropouts = [m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    with pytest.raises(ValueError):
        with get_injector(op_id, param_value=value)(model):
            pass
    assert [m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)] == dropouts
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())


def test_suc_changes_a_model_with_realistic_scores() -> None:
    model, arch = _models()["bert"]
    with torch.no_grad():
        for module in model.modules():
            for name in ("query", "key"):
                proj = getattr(module, name, None)
                if isinstance(proj, torch.nn.Linear):
                    proj.weight.mul_(40.0)
    clean = _observe(model, arch)
    state = copy.deepcopy(model.state_dict())
    with get_injector("SUC")(model):
        faulty = _observe(model, arch)
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
    assert _differs(faulty, clean)


@pytest.mark.parametrize("name", ["bert", "gpt2"])
def test_score_faults_need_the_eager_score_tensor(name: str) -> None:
    model, _ = _models()[name]
    if not _NEW_ATTENTION_API:
        pytest.skip("needs transformers >= 4.48")
    model.set_attn_implementation("sdpa")
    for op_id in ("SPD", "SUC", "VSH"):
        with pytest.raises(ValueError, match="eager"):
            with get_injector(op_id)(model):
                pass
