"""Tests for the runner's discard-on-failure machinery.

Covers the discard paths the runner enforces so a single broken
configuration cannot poison a benchmark batch:

  * verifier_failed     pre-flight verifier reports ok=False
  * runtime_error       fine_tune raises on a faulty seed
  * invalid_metric      fine_tune returns NaN/Inf
  * non_finite_trace    a faulty trace has an infinite feature or a
                        non-finite training loss
  * partial seeds       any one bad seed discards the whole config

Each test uses a fake ``fine_tune`` so the discard logic can be
exercised without HuggingFace or any real training.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest


# ─────────────────────────────────────────────────────────────────────────
# Test fixtures
# ─────────────────────────────────────────────────────────────────────────
def _config(operator_id: str = "QZQ", seed: int = 42):
    from defaultplusplus.deform.fault_config import FaultConfiguration

    return FaultConfiguration(
        model="fake-model",
        task="fake-task",
        operator_id=operator_id,
        layers=(),
        severity="low",
        param_value=None,
        seed=seed,
    )


class _FakeInjector:
    """Minimal context manager that satisfies the runner's interface."""

    def __init__(self, *_args, **_kwargs):
        self.entered = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def _injector_factory(_config):
    def _bind(_model=None):
        return _FakeInjector()
    # The runner calls injector_factory(config) and expects either a
    # FaultInjector or a callable that accepts a model and returns one.
    # Returning the _FakeInjector instance directly keeps the test focused.
    return _FakeInjector()


def _ok_fine_tune(model, task, seed, injector):
    # Faulty runs return a slightly different metric so the kill test
    # is non-degenerate. Clean=0.8 vs faulty=0.5 is a clean kill.
    return (0.5 if injector is not None else 0.8), {"seed": seed}


def _build_features(_clean_traces, _faulty_traces):
    return {"feat_0": 0.1, "feat_1": 0.2}


# ─────────────────────────────────────────────────────────────────────────
# OK path baseline (sanity check)
# ─────────────────────────────────────────────────────────────────────────
def test_ok_path_returns_status_ok_and_mutant() -> None:
    from defaultplusplus.benchmark.runner import (
        RunStatus, run_one_configuration,
    )

    outcome = run_one_configuration(
        config=_config(),
        injector_factory=_injector_factory,
        fine_tune=_ok_fine_tune,
        feature_builder=_build_features,
        higher_is_better=True,
        seeds=[1, 2, 3, 4, 5],
    )
    assert outcome.status == RunStatus.OK
    assert outcome.ok
    assert outcome.discard_reason is None
    assert outcome.mutant is not None
    assert outcome.mutant.feature_vector == {"feat_0": 0.1, "feat_1": 0.2}


def test_mutant_keeps_matched_clean_features() -> None:
    from defaultplusplus.benchmark.cli import default_feature_builder
    from defaultplusplus.benchmark.runner import run_one_configuration

    def _fine_tune(model, task, seed, injector):
        if injector is None:
            return 0.8, {"feat_0": 0.1 * seed}
        return 0.5, {"feat_0": 1.0}

    outcome = run_one_configuration(
        config=_config(), injector_factory=_injector_factory, fine_tune=_fine_tune,
        feature_builder=default_feature_builder, higher_is_better=True,
        seeds=[1, 2, 3, 4, 5],
    )
    assert outcome.mutant.feature_vector["feat_0"] == pytest.approx(1.0)
    assert outcome.mutant.reference_vector["feat_0"] == pytest.approx(0.3)


# ─────────────────────────────────────────────────────────────────────────
# verifier_failed
# ─────────────────────────────────────────────────────────────────────────
def test_verifier_failure_discards_config_before_finetune() -> None:
    from defaultplusplus.benchmark.runner import (
        RunStatus, run_one_configuration,
    )
    from defaultplusplus.deform.validation import VerificationResult

    fine_tune_called = []

    def _fail_fine_tune(*args, **kwargs):
        fine_tune_called.append(True)
        return 0.5, {}

    def _verifier_factory(_config):
        return VerificationResult(ok=False, message="targeted no parameters")

    outcome = run_one_configuration(
        config=_config(),
        injector_factory=_injector_factory,
        fine_tune=_fail_fine_tune,
        feature_builder=_build_features,
        higher_is_better=True,
        verifier_factory=_verifier_factory,
        seeds=[1, 2, 3, 4, 5],
    )

    assert outcome.status == RunStatus.VERIFIER_FAILED
    assert outcome.mutant is None
    assert "targeted no parameters" in (outcome.discard_reason or "")
    assert not fine_tune_called, "fine_tune must not be invoked after verifier fails"


def test_verifier_factory_exception_is_recorded_as_verifier_failed() -> None:
    from defaultplusplus.benchmark.runner import (
        RunStatus, run_one_configuration,
    )

    def _exploding_verifier(_config):
        raise RuntimeError("disk on fire")

    outcome = run_one_configuration(
        config=_config(),
        injector_factory=_injector_factory,
        fine_tune=_ok_fine_tune,
        feature_builder=_build_features,
        higher_is_better=True,
        verifier_factory=_exploding_verifier,
        seeds=[1, 2, 3, 4, 5],
    )
    assert outcome.status == RunStatus.VERIFIER_FAILED
    assert "disk on fire" in (outcome.discard_reason or "")


def test_verifier_pass_runs_to_completion() -> None:
    from defaultplusplus.benchmark.runner import (
        RunStatus, run_one_configuration,
    )
    from defaultplusplus.deform.validation import VerificationResult

    outcome = run_one_configuration(
        config=_config(),
        injector_factory=_injector_factory,
        fine_tune=_ok_fine_tune,
        feature_builder=_build_features,
        higher_is_better=True,
        verifier_factory=lambda _c: VerificationResult(ok=True),
        seeds=[1, 2, 3, 4, 5],
    )
    assert outcome.status == RunStatus.OK
    assert outcome.log.get("structural_verification") == "passed"


# ─────────────────────────────────────────────────────────────────────────
# runtime_error
# ─────────────────────────────────────────────────────────────────────────
def test_faulty_run_exception_discards_whole_config() -> None:
    from defaultplusplus.benchmark.runner import (
        RunStatus, run_one_configuration,
    )

    seeds_seen = []

    def _crashing_fine_tune(model, task, seed, injector):
        seeds_seen.append((seed, injector is not None))
        if injector is not None and seed == 3:
            raise ValueError("simulated NaN gradient")
        return (0.5 if injector is not None else 0.8), {"seed": seed}

    outcome = run_one_configuration(
        config=_config(),
        injector_factory=_injector_factory,
        fine_tune=_crashing_fine_tune,
        feature_builder=_build_features,
        higher_is_better=True,
        seeds=[1, 2, 3, 4, 5],
    )

    assert outcome.status == RunStatus.RUNTIME_ERROR
    assert outcome.mutant is None
    assert "ValueError" in (outcome.discard_reason or "")
    assert "seed=3" in (outcome.discard_reason or "")

    # Crucially: the runner stops on the first crash and never aggregates
    # a partial set of seeds.
    faulty_calls = [s for s, is_faulty in seeds_seen if is_faulty]
    assert faulty_calls == [1, 2, 3], (
        "runner should bail after the first faulty crash, not run "
        "remaining seeds and aggregate a partial result"
    )


# ─────────────────────────────────────────────────────────────────────────
# invalid_metric
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_faulty_metric_is_discarded(bad_value: float) -> None:
    from defaultplusplus.benchmark.runner import (
        RunStatus, run_one_configuration,
    )

    def _nan_fine_tune(model, task, seed, injector):
        if injector is not None and seed == 2:
            return bad_value, {"seed": seed}
        return (0.5 if injector is not None else 0.8), {"seed": seed}

    outcome = run_one_configuration(
        config=_config(),
        injector_factory=_injector_factory,
        fine_tune=_nan_fine_tune,
        feature_builder=_build_features,
        higher_is_better=True,
        seeds=[1, 2, 3, 4, 5],
    )
    assert outcome.status == RunStatus.INVALID_METRIC
    assert outcome.mutant is None
    assert "non-finite" in (outcome.discard_reason or "")


# ─────────────────────────────────────────────────────────────────────────
# non_finite_trace
# ─────────────────────────────────────────────────────────────────────────
_LOSS_COL = "train_loss__epoch_mean__phase_final_mean"


def _trace_fine_tune(bad_trace: dict):
    """Fake fine-tune whose faulty run on seed 3 returns ``bad_trace``."""
    def _fine_tune(model, task, seed, injector):
        if injector is None:
            return 0.8, {"feat_0": 0.1, _LOSS_COL: 1.0}
        if seed == 3:
            return 0.5, dict(bad_trace)
        return 0.5, {"feat_0": 0.4, _LOSS_COL: 1.0}
    return _fine_tune


@pytest.mark.parametrize("bad_trace", [
    {"feat_0": float("inf"), "train_loss__epoch_mean__phase_final_mean": 1.0},
    {"feat_0": -float("inf"), "train_loss__epoch_mean__phase_final_mean": 1.0},
    {"feat_0": 0.4, "train_loss": float("nan")},
    {"feat_0": 0.4, "train_loss__epoch_mean__phase_final_mean": float("nan"),
     "train_loss__epoch_std__phase_slope": float("nan")},
])
def test_non_finite_faulty_trace_is_discarded(bad_trace: dict) -> None:
    from defaultplusplus.benchmark.runner import (
        RunStatus, run_one_configuration,
    )

    outcome = run_one_configuration(
        config=_config(),
        injector_factory=_injector_factory,
        fine_tune=_trace_fine_tune(bad_trace),
        feature_builder=_build_features,
        higher_is_better=True,
        seeds=[1, 2, 3, 4, 5],
    )
    assert outcome.status == RunStatus.NON_FINITE_TRACE
    assert outcome.mutant is None
    assert "seed=3" in (outcome.discard_reason or "")
    assert outcome.discard_record()["status"] == "non_finite_trace"


def test_nan_feature_alone_is_kept() -> None:
    """A NaN feature means not measurable, so the configuration stays."""
    from defaultplusplus.benchmark.runner import (
        RunStatus, run_one_configuration,
    )

    nan_trace = {"feat_0": float("nan"),
                 "train_loss__epoch_mean__phase_final_mean": 1.0,
                 "train_loss__epoch_std__phase_slope": float("nan")}
    outcome = run_one_configuration(
        config=_config(),
        injector_factory=_injector_factory,
        fine_tune=_trace_fine_tune(nan_trace),
        feature_builder=_build_features,
        higher_is_better=True,
        seeds=[1, 2, 3, 4, 5],
    )
    assert outcome.status == RunStatus.OK
    assert outcome.mutant is not None


def test_feature_builder_keeps_unmeasured_features_nan() -> None:
    from defaultplusplus.benchmark.cli import default_feature_builder

    faulty = [{"a": 1.0, "b": float("nan")},
              {"a": float("nan"), "b": float("nan")},
              {"a": 3.0}]
    out = default_feature_builder([], faulty)
    assert out["a"] == pytest.approx(2.0)
    assert math.isnan(out["b"])

    out = default_feature_builder([], [{"a": 1.0}, {"c": 5.0}])
    assert out["a"] == pytest.approx(1.0)
    assert out["c"] == pytest.approx(5.0)
    assert math.isnan(default_feature_builder([], [{"d": "n/a"}])["d"])


def test_clean_run_failure_bubbles_up() -> None:
    """A clean failure points to an environment problem, so the runner
    lets it propagate to the person running the benchmark."""
    from defaultplusplus.benchmark.runner import run_one_configuration

    def _bad_clean(model, task, seed, injector):
        if injector is None:
            raise RuntimeError("dataset not on disk")
        return 0.5, {}

    with pytest.raises(RuntimeError, match="dataset not on disk"):
        run_one_configuration(
            config=_config(),
            injector_factory=_injector_factory,
            fine_tune=_bad_clean,
            feature_builder=_build_features,
            higher_is_better=True,
            seeds=[1, 2],
        )


# ─────────────────────────────────────────────────────────────────────────
# Discard log file
# ─────────────────────────────────────────────────────────────────────────
def test_status_json_records_discard_reason(tmp_path: Path) -> None:
    from defaultplusplus.benchmark.runner import (
        RunStatus, run_one_configuration,
    )

    def _crash(model, task, seed, injector):
        if injector is not None:
            raise RuntimeError("kaboom")
        return 0.8, {"seed": seed}

    outcome = run_one_configuration(
        config=_config(operator_id="QZQ", seed=7),
        injector_factory=_injector_factory,
        fine_tune=_crash,
        feature_builder=_build_features,
        higher_is_better=True,
        seeds=[7, 8, 9, 10, 11],
        output_dir=tmp_path,
    )
    assert outcome.status == RunStatus.RUNTIME_ERROR

    files = list(tmp_path.glob("*.status.json"))
    assert len(files) == 1
    record = json.loads(files[0].read_text())
    assert record["status"] == "runtime_error"
    assert record["operator_id"] == "QZQ"
    assert record["model"] == "fake-model"
    assert "kaboom" in record["discard_reason"]


def test_discard_record_payload_shape() -> None:
    from defaultplusplus.benchmark.runner import (
        RunOutcome, RunStatus,
    )

    outcome = RunOutcome(
        status=RunStatus.VERIFIER_FAILED,
        discard_reason="targeted no parameters",
        log={
            "config_id": "QZQ_lall_slow_seed42_fake_task",
            "operator_id": "QZQ",
            "model": "fake",
            "task": "task",
            "severity": "low",
            "layers": [],
        },
        duration_seconds=0.0,
    )
    record = outcome.discard_record()
    assert record["status"] == "verifier_failed"
    assert record["operator_id"] == "QZQ"
    assert record["reason"] == "targeted no parameters"


def test_cli_writes_discard_log_in_jsonl_format(tmp_path: Path) -> None:
    """The CLI helper persists one JSON object per discarded outcome."""
    from defaultplusplus.benchmark.cli import _write_discard_log
    from defaultplusplus.benchmark.runner import RunOutcome, RunStatus

    outcomes = [
        RunOutcome(
            status=RunStatus.VERIFIER_FAILED,
            discard_reason="no parameters matched",
            log={"config_id": "A", "operator_id": "QZQ",
                 "model": "m", "task": "t", "severity": "low", "layers": []},
        ),
        RunOutcome(
            status=RunStatus.RUNTIME_ERROR,
            discard_reason="ValueError: simulated NaN",
            log={"config_id": "B", "operator_id": "FCA",
                 "model": "m", "task": "t", "severity": "high", "layers": [3]},
        ),
    ]
    log_path = tmp_path / "out.discarded.jsonl"
    _write_discard_log(log_path, outcomes)

    lines = log_path.read_text().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    second = json.loads(lines[1])
    assert first["config_id"] == "A"
    assert first["status"] == "verifier_failed"
    assert second["config_id"] == "B"
    assert second["status"] == "runtime_error"
    assert second["layers"] == [3]


def test_cli_print_discard_summary_groups_by_status(capsys) -> None:
    from defaultplusplus.benchmark.cli import _print_discard_summary
    from defaultplusplus.benchmark.runner import RunOutcome, RunStatus

    outcomes = [
        RunOutcome(status=RunStatus.VERIFIER_FAILED, discard_reason="x", log={}),
        RunOutcome(status=RunStatus.VERIFIER_FAILED, discard_reason="y", log={}),
        RunOutcome(status=RunStatus.RUNTIME_ERROR,   discard_reason="z", log={}),
    ]
    _print_discard_summary(outcomes)
    out = capsys.readouterr().out
    assert "verifier_failed=2" in out
    assert "runtime_error=1" in out


# ─────────────────────────────────────────────────────────────────────────
# Dataset rows: killed mutants only, survivors to the discard log
# ─────────────────────────────────────────────────────────────────────────
def _mutant(killed: bool):
    from defaultplusplus.deform.fault_config import Mutant

    return Mutant(config=_config(), clean_metrics=(0.8,) * 5,
                  faulty_metrics=(0.5 if killed else 0.8,) * 5,
                  p_value=1 / 32 if killed else 1.0, killed=killed,
                  feature_vector={"feat_0": 0.3})


def test_writer_writes_killed_mutants_as_faulty_rows(tmp_path: Path) -> None:
    import csv
    from defaultplusplus.benchmark.dataset_writer import DatasetWriter

    out = tmp_path / "bench.csv"
    writer = DatasetWriter(out, fixed_columns=["feat_0"])
    writer.append(_mutant(killed=True))
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 1
    assert rows[0]["is_faulty"] == "1"
    assert rows[0]["label"] == "faulty"
    assert rows[0]["fault_category"] == "qkv"
    assert "_seed" not in rows[0]["Identifier"]


def test_writer_refuses_surviving_mutants(tmp_path: Path) -> None:
    from defaultplusplus.benchmark.dataset_writer import DatasetWriter, survivor_record

    writer = DatasetWriter(tmp_path / "bench.csv", fixed_columns=["feat_0"])
    survivor = _mutant(killed=False)
    with pytest.raises(ValueError, match="survived"):
        writer.append(survivor)
    record = survivor_record(survivor)
    assert record["status"] == "survived"
    assert record["p_value"] == 1.0


def test_discard_log_holds_survivors(tmp_path: Path) -> None:
    from defaultplusplus.benchmark.cli import _write_discard_log
    from defaultplusplus.benchmark.dataset_writer import survivor_record

    path = tmp_path / "out.discarded.jsonl"
    _write_discard_log(path, [], extra=[survivor_record(_mutant(killed=False))])
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["status"] for r in lines] == ["survived"]
    assert lines[0]["features"] == {"feat_0": 0.3}
    assert lines[0]["fault_category"] == "qkv"
    assert lines[0]["fault_subcategory"]


def test_feature_builder_returns_absolute_faulty_features() -> None:
    """Single-run inference: rows hold the faulty run's own features."""
    from defaultplusplus.benchmark.cli import default_feature_builder

    clean = [{"a": 10.0, "b": 1.0}, {"a": 12.0, "b": 1.0}]
    faulty = [{"a": 2.0, "b": 4.0}, {"a": 4.0, "b": 6.0}]
    assert default_feature_builder(clean, faulty) == {"a": 3.0, "b": 5.0}


# ─────────────────────────────────────────────────────────────────────────
# Mutation score and clean-versus-clean false-positive rate
# ─────────────────────────────────────────────────────────────────────────
def test_mutation_score_per_operator_and_average() -> None:
    from defaultplusplus.deform import mutation_score

    result = mutation_score([("QZQ", True), ("QZQ", False), ("FSW", True),
                             ("FSW", True), ("FSW", True), ("FSW", False)])
    assert result["per_operator"]["QZQ"] == {"killed": 1, "total": 2, "score": 0.5}
    assert result["per_operator"]["FSW"]["score"] == 0.75
    assert result["overall"] == pytest.approx(0.625)
    assert mutation_score([])["overall"] is None


def test_clean_false_positive_rate_counts_all_eligible_pairs() -> None:
    from defaultplusplus.deform import clean_false_positive_rate

    same = ([0.90, 0.91, 0.89, 0.92, 0.90], [0.91, 0.90, 0.92, 0.89, 0.91])
    drop = ([0.90, 0.91, 0.89, 0.92, 0.90], [0.80, 0.81, 0.79, 0.82, 0.80])
    result = clean_false_positive_rate([same, drop, same, same], higher_is_better=True)
    assert result == {"flagged": 1, "eligible": 4, "rate": 0.25}
    assert clean_false_positive_rate([], True)["rate"] is None


def test_sign_flip_direction_matches_eq4() -> None:
    from defaultplusplus.deform import sign_flip_permutation_test

    clean = [0.9, 0.9, 0.9, 0.9, 0.9]
    worse = [0.8, 0.8, 0.8, 0.8, 0.8]
    assert sign_flip_permutation_test(clean, worse, higher_is_better=True) == 1 / 32
    assert sign_flip_permutation_test(worse, clean, higher_is_better=True) == 1.0
    assert sign_flip_permutation_test(worse, clean, higher_is_better=False) == 1 / 32


# ─────────────────────────────────────────────────────────────────────────
# Decoder metric: cached decoding exercises KV-cache faults
# ─────────────────────────────────────────────────────────────────────────
def _tiny_lm_eval():
    transformers = pytest.importorskip("transformers")
    import torch
    from defaultplusplus.benchmark.cli import _TorchDictDataset

    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=100, n_embd=32, n_layer=2, n_head=4, n_positions=64))
    model.set_attn_implementation("eager")
    ids = torch.randint(3, 100, (4, 20))
    mask = torch.ones_like(ids)
    mask[2:, 15:] = 0
    return model, _TorchDictDataset({"input_ids": ids, "attention_mask": mask})


def test_cached_log_perplexity_matches_a_full_forward() -> None:
    import torch
    from defaultplusplus.benchmark.cli import cached_log_perplexity

    model, ds = _tiny_lm_eval()
    ids, mask = ds.columns["input_ids"], ds.columns["attention_mask"]
    model.eval()
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask).logits
    logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    nll = -logp.gather(-1, ids[:, 1:, None]).squeeze(-1)
    keep = mask[:, 1:].bool()
    expected = float(nll[keep].mean())
    assert cached_log_perplexity(model, ds, batch_size=2) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("op_id, value", [("CST", "all"), ("CDU", None), ("COB", 1),
                                          ("CTR", 8), ("CLK", None)])
def test_cache_faults_reach_the_decoder_metric(op_id: str, value) -> None:
    from defaultplusplus.benchmark.cli import cached_log_perplexity
    from defaultplusplus.deform import get_injector

    model, ds = _tiny_lm_eval()
    clean = cached_log_perplexity(model, ds, batch_size=2)
    with get_injector(op_id, param_value=value)(model):
        faulty = cached_log_perplexity(model, ds, batch_size=2)
    assert abs(faulty - clean) > 1e-4, (op_id, clean, faulty)


def test_decoder_loader_raises_when_dataset_is_unavailable(monkeypatch) -> None:
    import datasets
    from defaultplusplus.benchmark import cli

    def unavailable(*_args, **_kwargs):
        raise ConnectionError("hub offline")

    monkeypatch.setattr(datasets, "load_dataset", unavailable)
    with pytest.raises(RuntimeError, match="lambada"):
        cli.load_decoder_dataset("lambada", tokenizer=None, max_train=4, max_eval=4,
                                 max_length=16)
    with pytest.raises(RuntimeError, match="sst2"):
        cli.load_encoder_dataset("sst2", tokenizer=None, max_train=4, max_eval=4,
                                 max_length=16)
