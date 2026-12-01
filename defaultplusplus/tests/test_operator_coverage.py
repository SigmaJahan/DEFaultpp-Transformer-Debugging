from __future__ import annotations

import torch
import torch.nn as nn


EXPECTED_OPERATOR_IDS = [
    "MZM", "MIM", "MRM", "MCB",
    "QZQ", "QZK", "QZV", "QSW", "QTH", "QFG", "QHD",
    "SDS", "SPD", "SUC",
    "POE", "PSI", "PTL",
    "KSB", "KMD", "KFT", "KRP", "KMC",
    "VSH", "VEC",
    "CST", "CDU", "COB", "CTR", "CLK",
    "ETZ", "ESW", "ESS", "EZD",
    "FSW", "FDN", "FCA", "FRG", "FWI",
    "NSG", "NZG", "NSB", "NCE", "NWD",
    "RRS", "RSR", "RIN", "RGC", "RDR",
    "OSL", "OZR", "ORI", "OOD",
]


def test_operator_catalog_has_exact_expected_ids() -> None:
    from defaultplusplus.deform import OPERATORS

    assert list(OPERATORS.keys()) == EXPECTED_OPERATOR_IDS
    assert len(OPERATORS) == 52


def test_catalog_has_twelve_categories() -> None:
    from defaultplusplus.deform import OPERATORS, OperatorComponent

    categories = {op.component for op in OPERATORS.values()}
    assert categories == set(OperatorComponent)
    assert len(categories) == 12


def test_root_cause_label_space_has_expected_classes() -> None:
    """Encoders cover 40 root causes in 11 categories. Decoders cover 45 in 12."""
    from defaultplusplus.deform import root_cause_label_space

    enc = root_cause_label_space("encoder")
    dec = root_cause_label_space("decoder")

    assert sum(len(v) for v in enc.values()) == 40
    assert len(enc) == 11
    assert sum(len(v) for v in dec.values()) == 45
    assert len(dec) == 12


def test_every_operator_has_registered_injector_class() -> None:
    from defaultplusplus.deform import OPERATORS, FaultInjector, get_injector

    for op_id in EXPECTED_OPERATOR_IDS:
        injector_cls = get_injector(op_id)
        injector = injector_cls(nn.Linear(2, 2))
        assert isinstance(injector, FaultInjector), op_id

    assert set(EXPECTED_OPERATOR_IDS) == set(OPERATORS)


class _BertLikeAttention(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.self = nn.Module()
        self.self.query = nn.Linear(dim, dim)
        self.self.key = nn.Linear(dim, dim)
        self.self.value = nn.Linear(dim, dim)


class _BertLikeBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention = _BertLikeAttention()


class _BertLikeModel(nn.Module):
    def __init__(self, n_layers: int = 2) -> None:
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([_BertLikeBlock() for _ in range(n_layers)])


def test_qsw_swaps_q_and_k_outputs_during_the_forward_pass() -> None:
    """QSW is a dynamic fault: the query projection returns the key
    projection's output and the reverse. Weights stay unchanged and the
    original forwards come back on exit."""
    from defaultplusplus.deform import get_injector

    model = _BertLikeModel(n_layers=2)
    x = torch.randn(3, 16)
    weights = {n: p.detach().clone() for n, p in model.named_parameters()}
    expected = [(b.attention.self.key(x), b.attention.self.query(x)) for b in model.encoder.layer]

    with get_injector("QSW")(model):
        for block, (k_out, q_out) in zip(model.encoder.layer, expected):
            attn = block.attention.self
            assert torch.allclose(attn.query(x), k_out)
            assert torch.allclose(attn.key(x), q_out)
        for n, p in model.named_parameters():
            assert torch.equal(p, weights[n])

    for block, (k_out, q_out) in zip(model.encoder.layer, expected):
        attn = block.attention.self
        assert "forward" not in attn.query.__dict__
        assert torch.allclose(attn.query(x), q_out)


def test_qsw_respects_the_layer_set() -> None:
    from defaultplusplus.deform import get_injector

    model = _BertLikeModel(n_layers=2)
    x = torch.randn(3, 16)
    first, second = (b.attention.self for b in model.encoder.layer)
    clean_first = first.query(x)
    with get_injector("QSW", layers=(2,))(model):
        assert torch.allclose(first.query(x), clean_first)
        assert "forward" not in first.query.__dict__
        assert "forward" in second.query.__dict__


def test_structural_verifier_rejects_silent_static_noop() -> None:
    """A static fault that claims targets but mutates nothing must fail."""
    from defaultplusplus.deform import StructuralVerifier
    from defaultplusplus.deform.injection import StaticFault

    class _NoOpStatic(StaticFault):
        def parameters_to_mutate(self, model):
            return [model.weight]

        def mutate_parameters(self, params):
            pass  # silently do nothing

    model = nn.Linear(4, 4)
    verifier = StructuralVerifier()
    result = verifier.verify_static(model, _NoOpStatic(model), ["weight"])
    assert not result.ok
    assert "no parameter change" in result.message


# ─────────────────────────────────────────────────────────────────────────
# Severity grid
# ─────────────────────────────────────────────────────────────────────────
def test_binary_operators_yield_one_configuration() -> None:
    from defaultplusplus.benchmark.config_grid import (
        BINARY_SEVERITY, BenchmarkSpec, enumerate_configurations,
    )

    spec = BenchmarkSpec(arch="encoder", models=("m",), tasks=("sst2",),
                         operators=("QZQ",), layer_sets=((1,),), seeds=(42,))
    configs = list(enumerate_configurations(spec))
    assert len(configs) == 1
    assert configs[0].severity == BINARY_SEVERITY
    assert configs[0].param_value is None


def test_every_listed_value_is_reachable_once() -> None:
    from defaultplusplus.benchmark.config_grid import (
        BenchmarkSpec, enumerate_configurations,
    )
    from defaultplusplus.deform import OPERATORS

    for op_id in ("FCA", "CST", "MRM", "KFT", "ETZ", "KRP"):
        op = OPERATORS[op_id]
        arch = "decoder" if op.scope == "decoder" else "encoder"
        spec = BenchmarkSpec(arch=arch, models=("m",), tasks=("t",), operators=(op_id,),
                             layer_sets=((),), seeds=(42,))
        values = [c.param_value for c in enumerate_configurations(spec)]
        assert values == list(op.param_grid), op_id
    fca = [c.param_value for c in enumerate_configurations(BenchmarkSpec(
        arch="encoder", models=("m",), tasks=("t",), operators=("FCA",),
        layer_sets=((),), seeds=(42,)))]
    assert fca == ["ReLU", "GELU", "Tanh", "Sigmoid"]


def test_severity_labels_follow_the_low_to_high_order() -> None:
    from defaultplusplus.benchmark.config_grid import severity_settings, severity_to_param
    from defaultplusplus.deform import OPERATORS

    assert [s for s, _ in severity_settings(OPERATORS["ETZ"])] == ["low", "medium", "high"]
    assert [s for s, _ in severity_settings(OPERATORS["MRM"])] == ["low", "high"]
    assert severity_to_param(OPERATORS["ETZ"], "high") == 0.5
    # Shorter retained lengths are stronger faults.
    assert severity_to_param(OPERATORS["CTR"], "low") > severity_to_param(OPERATORS["CTR"], "high")
    assert severity_to_param(OPERATORS["PTL"], "low") > severity_to_param(OPERATORS["PTL"], "high")
    for op_id in ("FSW", "NSG", "RSR", "OSL", "ESS"):
        grid = OPERATORS[op_id].param_grid
        assert list(grid) == sorted(grid) and grid[0] > 1.0, op_id


def test_model_level_operators_ignore_layer_sets() -> None:
    from defaultplusplus.benchmark.config_grid import BenchmarkSpec, enumerate_configurations

    spec = BenchmarkSpec(arch="encoder", models=("m",), tasks=("t",),
                         operators=("ETZ", "FSW"), layer_sets=((1,), (4,), ()),
                         severities=("low",), seeds=(42,))
    by_op: dict = {}
    for c in enumerate_configurations(spec):
        by_op.setdefault(c.operator_id, []).append(c.layers)
    assert by_op["ETZ"] == [()]
    assert by_op["FSW"] == [(1,), (4,), ()]


# ─────────────────────────────────────────────────────────────────────────
# Layer convention and exact targets
# ─────────────────────────────────────────────────────────────────────────
def test_layer_l_maps_to_block_index_l_minus_one() -> None:
    from defaultplusplus.deform.operator_impls.runtime_faults import block_index, matches_layer

    assert block_index("bert.encoder.layer.3.attention.self.query.weight") == 3
    assert block_index("transformer.h.0.ln_1.weight") == 0
    assert block_index("transformer.wte.weight") is None
    assert matches_layer("transformer.h.0.mlp.c_fc.weight", (1,))
    assert not matches_layer("transformer.h.1.mlp.c_fc.weight", (1,))
    # ``ln_1`` in block 0 is not block 1.
    assert not matches_layer("transformer.h.0.ln_1.weight", (2,))


def _tiny(name: str):
    transformers = __import__("pytest").importorskip("transformers")
    torch.manual_seed(0)
    if name == "bert":
        cfg = transformers.BertConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                      intermediate_size=37, vocab_size=100,
                                      max_position_embeddings=64, num_labels=2)
        model = transformers.BertForSequenceClassification(cfg)
    elif name == "distilbert":
        cfg = transformers.DistilBertConfig(vocab_size=100, dim=32, n_layers=2, n_heads=4,
                                            hidden_dim=37, max_position_embeddings=64)
        model = transformers.DistilBertForSequenceClassification(cfg)
    else:
        cfg = transformers.GPT2Config(vocab_size=100, n_embd=32, n_layer=2, n_head=4,
                                      n_positions=64)
        model = transformers.GPT2LMHeadModel(cfg)
    model.set_attn_implementation("eager")
    return model


def test_static_operator_touches_only_the_named_layer() -> None:
    from defaultplusplus.deform import get_expected_parameter_names, get_injector

    model = _tiny("bert")
    names = get_expected_parameter_names(model, get_injector("QZQ", layers=(2,))(model))
    assert names == ["bert.encoder.layer.1.attention.self.query.weight"]


def test_fsw_targets_only_ffn_weights() -> None:
    from defaultplusplus.deform import get_expected_parameter_names, get_injector

    bert = _tiny("bert")
    names = get_expected_parameter_names(bert, get_injector("FSW", layers=(1,))(bert))
    assert names == ["bert.encoder.layer.0.intermediate.dense.weight",
                     "bert.encoder.layer.0.output.dense.weight"]
    gpt2 = _tiny("gpt2")
    names = get_expected_parameter_names(gpt2, get_injector("FWI", layers=(1,))(gpt2))
    assert names == ["transformer.h.0.mlp.c_fc.weight", "transformer.h.0.mlp.c_proj.weight"]


def test_fdn_zeroes_hidden_neurons_of_a_conv1d_ffn() -> None:
    from defaultplusplus.deform import get_injector

    model = _tiny("gpt2")
    c_fc = model.transformer.h[0].mlp.c_fc  # Conv1D: (in, hidden)
    with get_injector("FDN", layers=(1,), param_value=0.25)(model):
        zero_cols = (c_fc.weight == 0).all(dim=0)
        assert int(zero_cols.sum()) == round(0.25 * c_fc.weight.shape[1])
        assert not (c_fc.weight == 0).all(dim=1).any()


def test_ess_is_not_applicable_without_a_type_embedding() -> None:
    import pytest
    from defaultplusplus.deform import get_injector

    model = _tiny("gpt2")
    with pytest.raises(ValueError, match="found no"):
        with get_injector("ESS")(model):
            pass


def test_dynamic_operators_target_exact_modules() -> None:
    from defaultplusplus.deform import get_expected_modules, get_injector

    bert = _tiny("bert")
    osl = get_expected_modules(bert, get_injector("OSL")(bert))
    assert osl == [bert.classifier]
    mzm = get_expected_modules(bert, get_injector("MZM", layers=(1,))(bert))
    assert mzm == [bert.bert.encoder.layer[0].attention.self]
    rrs = get_expected_modules(bert, get_injector("RRS", layers=(2,))(bert))
    block = bert.bert.encoder.layer[1]
    assert rrs == [block.attention.output, block.output]
    spd = get_expected_modules(bert, get_injector("SPD", layers=(2,))(bert))
    assert spd == [block.attention.self]


def test_rrs_removes_the_skip_connection() -> None:
    from defaultplusplus.deform import get_injector

    model = _tiny("distilbert").eval()
    block = model.distilbert.transformer.layer[0]
    x = torch.randn(2, 5, 32)
    with torch.no_grad(), get_injector("RRS", layers=(1,))(model):
        attn_out = block.attention(x)[0]
    with torch.no_grad():
        clean = block.attention(x)[0]
    assert torch.allclose(attn_out, clean - x, atol=1e-6)


def test_vsh_keeps_one_effective_head() -> None:
    from defaultplusplus.deform import get_injector

    model = _tiny("bert").eval()
    attn = model.bert.encoder.layer[0].attention.self
    x = torch.randn(1, 6, 32)
    with torch.no_grad(), get_injector("VSH", layers=(1,))(model):
        out = attn(x)[0]
    assert torch.count_nonzero(out[..., 8:]) == 0  # heads 2..4 of size 8
    assert torch.count_nonzero(out[..., :8]) > 0


def test_krp_precisions_differ() -> None:
    from defaultplusplus.deform import get_injector

    model = _tiny("bert").eval()
    ids = torch.randint(3, 100, (2, 8))
    with torch.no_grad():
        clean = model(input_ids=ids).logits
        outs = {}
        for mode in ("tf32", "fp16", "bf16"):
            with get_injector("KRP", param_value=mode)(model):
                outs[mode] = model(input_ids=ids).logits
    for mode, out in outs.items():
        assert not torch.equal(out, clean), mode
    assert not torch.equal(outs["tf32"], outs["fp16"])
    assert not torch.equal(outs["fp16"], outs["bf16"])


def test_kmd_sets_configured_and_kernel_dropout() -> None:
    from defaultplusplus.deform import get_injector

    model = _tiny("bert")
    attn = model.bert.encoder.layer[0].attention.self
    with get_injector("KMD", param_value=(0.1, 0.4))(model):
        assert model.config.attention_probs_dropout_prob == 0.1
        assert attn.dropout.p == 0.4
    assert attn.dropout.p == 0.1


def test_fca_reaches_every_activation_and_refuses_the_current_one() -> None:
    import pytest
    from defaultplusplus.deform import get_injector

    model = _tiny("gpt2")  # gelu_new differs from exact GELU
    for act in ("ReLU", "GELU", "Tanh", "Sigmoid"):
        with get_injector("FCA", param_value=act)(model):
            assert type(model.transformer.h[0].mlp.act).__name__ == act
    bert = _tiny("bert")  # exact GELU already
    with pytest.raises(ValueError, match="equals"):
        with get_injector("FCA", param_value="GELU")(bert):
            pass


def test_ood_changes_the_output_dimension_and_restores_it() -> None:
    from defaultplusplus.deform import get_injector

    model = _tiny("bert").eval()
    ids = torch.randint(3, 100, (2, 8))
    labels = torch.tensor([0, 1])
    with get_injector("OOD", param_value=2)(model):
        out = model(input_ids=ids, labels=labels)
        assert out.logits.shape == (2, 4)
        assert model.num_labels == 4
    assert model.num_labels == 2 and model.config.num_labels == 2
    assert model(input_ids=ids).logits.shape == (2, 2)


def test_ozr_settings_zero_distinct_rows() -> None:
    from defaultplusplus.deform import get_injector

    model = _tiny("bert")
    zeroed = {}
    for choice in ("rare", "balanced", "all"):
        with get_injector("OZR", param_value=choice)(model):
            zeroed[choice] = tuple(int(i) for i in
                                   (model.classifier.weight == 0).all(dim=1).nonzero().flatten())
    assert zeroed == {"rare": (1,), "balanced": (0,), "all": (0, 1)}


def test_structural_verifier_checks_the_severity_magnitude() -> None:
    from defaultplusplus.deform import StructuralVerifier, get_expected_parameter_names, get_injector

    model = _tiny("bert")
    verifier = StructuralVerifier()
    for op_id, value in (("FSW", 2.0), ("NSB", 0.5), ("ETZ", 0.3), ("QZK", None), ("QTH", "all")):
        injector = get_injector(op_id, layers=() if op_id == "ETZ" else (1,),
                                param_value=value)(model)
        expected = get_expected_parameter_names(model, injector)
        result = verifier.verify_static(model, injector, expected,
                                        expected_severity=injector.expected_relative_change)
        assert result.ok, (op_id, result.message)
    injector = get_injector("FSW", layers=(1,), param_value=2.0)(model)
    result = verifier.verify_static(model, injector,
                                    get_expected_parameter_names(model, injector),
                                    expected_severity=0.5)
    assert not result.ok and "Severity mismatch" in result.message
