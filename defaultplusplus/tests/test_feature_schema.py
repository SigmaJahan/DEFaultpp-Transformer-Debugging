"""Feature schema, the layer -> epoch -> phase aggregation, and fold processing."""
from __future__ import annotations

import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from defaultplusplus.extraction.feature_schema import (
    StepRecorder,
    build_schema_features,
    layer_metrics,
    schema_columns,
    step_metrics,
)

BENCH = Path(os.environ.get("DEFAULTPP_DATA", Path(__file__).resolve().parents[2] / "data"))


def test_schema_columns_match_group_counts():
    assert len(layer_metrics("encoder")) == 15
    assert len(layer_metrics("decoder")) == 16
    assert len(step_metrics("encoder")) == 21 + 10
    assert len(step_metrics("decoder")) == 21 + 12
    assert len(schema_columns("encoder")) == 1600
    assert len(schema_columns("decoder")) == 1705
    assert len(set(schema_columns("decoder"))) == 1705


@pytest.mark.parametrize("arch", ["encoder", "decoder"])
def test_schema_columns_match_bench_csv(arch):
    path = BENCH / f"{arch}_dataset.csv"
    if not path.exists():
        pytest.skip("benchmark CSV not present in DEFAULTPP_DATA or data/")
    header = path.read_text().split("\n", 1)[0].split(",")
    assert sorted(c for c in header if "__" in c) == sorted(schema_columns(arch))


def _recorder() -> StepRecorder:
    """Six layers, three epochs of two steps.

    Layer values at global step s: [s, s+2, 10+4*(s%2), 10+4*(1-s%2), 0, 7s].
    Per step: early mean s+1, early std 1, mid mean 12, mid std 2, final 7s.
    """
    rec = StepRecorder("encoder", num_layers=6)
    for epoch in range(3):
        for k in range(2):
            s = 2 * epoch + k
            row = [s, s + 2, 10 + 4 * (s % 2), 10 + 4 * (1 - s % 2), 0, 7 * s]
            metrics = {f"L{i}_attention_entropy": float(v) for i, v in enumerate(row)}
            metrics["train_loss"] = float(6 - s)
            rec.record(metrics)
        rec.end_epoch()
    return rec


def test_layer_then_epoch_then_phase():
    f = build_schema_features(_recorder(), {})
    p = "attention_entropy__"
    assert f[p + "layer_early_mean__epoch_mean__phase_early_mean"] == pytest.approx(1.5)
    assert f[p + "layer_early_mean__epoch_std__phase_early_mean"] == pytest.approx(0.5)
    assert f[p + "layer_early_std__epoch_mean__phase_mid_mean"] == pytest.approx(1.0)
    # The mid-band std is taken across layers at each step (2.0). Taking
    # epoch means first would give 0.0, since both mid layers average 12.
    assert f[p + "layer_mid_std__epoch_mean__phase_final_mean"] == pytest.approx(2.0)
    assert f[p + "layer_mid_mean__epoch_std__phase_mid_mean"] == pytest.approx(0.0)
    # Burst is the 95th percentile of the epoch's step values: [5, 6] -> 5.95.
    assert f[p + "layer_early_mean__epoch_burst__phase_final_value"] == pytest.approx(5.95)
    # Epoch means of 7s are [3.5, 17.5, 31.5].
    assert f[p + "final_layer_value__epoch_mean__phase_slope"] == pytest.approx(14.0)


def test_step_metric_and_missing_metric():
    f = build_schema_features(_recorder(), {})
    assert f["train_loss__epoch_mean__phase_early_mean"] == pytest.approx(5.5)
    assert f["train_loss__epoch_mean__phase_slope"] == pytest.approx(-2.0)
    assert f["train_loss__epoch_burst__phase_early_mean"] == pytest.approx(5.95)
    assert f["train_loss__epoch_std__phase_final_value"] == pytest.approx(0.5)
    # Never measured: every column is NaN.
    for name in ("cka_layer_sim__layer_mid_mean__epoch_mean__phase_slope",
                 "positional_sensitivity__epoch_burst__phase_final_mean",
                 "validation_ece__phase_final_value"):
        assert math.isnan(f[name])


def test_missing_layer_value_is_ignored():
    rec = StepRecorder("encoder", num_layers=3)
    for epoch in range(3):
        rec.record({"L0_ffn_out_norm": 1.0, "L2_ffn_out_norm": 5.0})
        rec.end_epoch()
    f = build_schema_features(rec, {})
    assert f["ffn_out_norm__layer_early_mean__epoch_mean__phase_final_value"] == 1.0
    assert math.isnan(f["ffn_out_norm__layer_mid_mean__epoch_mean__phase_final_value"])
    assert f["ffn_out_norm__final_layer_value__epoch_mean__phase_final_value"] == 5.0


def test_validation_mapping():
    rec = _recorder()
    hist = {"val_primary_metric": [(1, 0.5), (2, 0.7), (3, 0.9)],
            "val_accuracy": [(1, 0.1), (2, 0.1), (3, 0.1)],
            "val_ece": [(1, 0.2), (2, 0.1), (3, 0.05)]}
    f = build_schema_features(rec, hist)
    assert f["validation_primary_metric__phase_final_value"] == 0.9
    assert f["validation_ece__phase_early_mean"] == 0.2

    dec = StepRecorder("decoder", num_layers=2)
    dec.record({"train_loss": 1.0})
    dec.end_epoch()
    out = build_schema_features(dec, {"val_loss": [(1, math.log(20.0))]})
    assert out["validation_primary_metric__phase_final_value"] == pytest.approx(math.log1p(20.0))
    out = build_schema_features(dec, {"val_perplexity": [(1, 20.0)], "val_loss": [(1, 9.0)]})
    assert out["validation_primary_metric__phase_final_value"] == pytest.approx(math.log1p(20.0))


@pytest.mark.parametrize("arch,n_groups", [("encoder", 12), ("decoder", 13)])
def test_every_column_has_a_feature_group(arch, n_groups):
    from defaultplusplus.processing.feature_groups import assign_feature_to_group

    groups = defaultdict(set)
    for col in schema_columns(arch):
        groups[assign_feature_to_group(col)].add(col.split("__")[0])
    assert None not in groups
    assert len(groups) == n_groups
    assert groups["representation_drift"] == {"cka_layer_sim"}
    assert "grad_norm_volatility" in groups["training_dynamics"]
    assert "grad_norm_qkv" in groups["qkv_alignment"]
    assert "update_ratio_emb" in groups["embedding"]


def test_cv_filter_drops_near_constant_columns():
    from defaultplusplus.processing.feature_processor import apply_processing_in_fold

    rng = np.random.default_rng(0)
    n = 40
    names = ["attention_entropy__a", "train_loss__b", "logit_entropy__c", "ffn_out_norm__d"]
    X = np.column_stack([
        rng.normal(5.0, 1.0, n),          # CV ~ 0.2, kept
        np.full(n, 3.0),                  # constant, dropped
        5.0 + rng.normal(0, 0.001, n),    # CV ~ 2e-4, dropped
        rng.normal(0.0, 1.0, n),          # mean ~ 0, kept
    ])
    is_faulty = np.zeros(n, dtype=bool)
    X_tr, X_te, kept, groups, log = apply_processing_in_fold(X, X[:5], names, is_faulty, "encoder")
    assert kept == ["attention_entropy__a", "ffn_out_norm__d"]
    assert X_tr.shape == (n, 2) and X_te.shape == (5, 2)
    assert groups == {"attention": [0], "ffn_output": [1]}
    assert log["cv_filter"]["n_dropped"] == 2


def test_missing_values_filled_from_fault_free_runs():
    from defaultplusplus.processing.feature_processor import FeatureProcessor

    X = np.array([[1.0], [2.0], [3.0], [100.0], [200.0], [np.nan]])
    is_faulty = np.array([0, 0, 0, 1, 1, 1])
    proc = FeatureProcessor("encoder").fit(X, ["attention_entropy__x"], is_faulty)
    out, _, _ = proc.transform(np.array([[np.nan], [7.0]]), ["attention_entropy__x"])
    assert out[0, 0] == 2.0  # median of the fault-free runs, not of all runs
    assert out[1, 0] == 7.0
