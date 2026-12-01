"""The benchmark runner's CSV loads in the training driver, and rows of
one configuration under several seeds become one example."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "hierarchical_graph_category_rootcause"))


def _write_benchmark(path: Path) -> None:
    from defaultplusplus.benchmark.dataset_writer import DatasetWriter
    from defaultplusplus.deform.fault_config import (
        CleanVariant, CorrectSample, FaultConfiguration, Mutant,
    )

    writer = DatasetWriter(path, fixed_columns=["feat_0", "feat_1"], arch="encoder",
                           seeds=(42, 123, 456, 789, 101112))
    ops = [("QZQ", "parameter_initialization"), ("MZM", "mask_application")]
    for i, model in enumerate(["m1", "m2", "m3", "m4", "m5", "m6"]):
        for op, _ in ops:
            config = FaultConfiguration(model=model, task="sst2", operator_id=op,
                                        layers=(1,), severity="fixed", param_value=None,
                                        seed=42)
            writer.append(Mutant(config=config, clean_metrics=(0.9,) * 5,
                                 faulty_metrics=(0.5,) * 5, p_value=1 / 32, killed=True,
                                 feature_vector={"feat_0": 1.0 + i, "feat_1": 2.0},
                                 reference_vector={"feat_0": 0.5, "feat_1": 1.5}))
            variant = CleanVariant(model=model, task="sst2", variant_seed=7 + i,
                                   variant_index=len(op) + i + (op == "MZM"))
            writer.append_correct_sample(CorrectSample(
                variant=variant, p_value=0.5, retained=True,
                feature_vector={"feat_0": 0.1 * i, "feat_1": 0.2},
                reference_vector={"feat_0": 0.1, "feat_1": 0.2}))


def test_runner_csv_loads_in_training_driver(tmp_path, monkeypatch) -> None:
    _write_benchmark(tmp_path / "encoder_dataset.csv")
    monkeypatch.setenv("DEFAULTPP_DATA", str(tmp_path))
    for mod in ("repo_paths", "train"):
        sys.modules.pop(mod, None)
    train = importlib.import_module("train")

    ref = pd.read_csv(tmp_path / "encoder_dataset.reference.csv")
    rows = pd.read_csv(tmp_path / "encoder_dataset.csv")
    assert list(ref["Identifier"]) == list(rows["Identifier"])
    assert list(ref.columns) == ["Identifier", "feat_0", "feat_1"]

    data = train.load_data("encoder")
    assert data["feature_names"] == ["feat_0", "feat_1"]
    assert data["X"].shape == (24, 2)
    assert int(data["y_detect"].sum()) == 12
    assert set(data["category_names"]) == {"qkv", "masking"}
    assert len(set(data["groups"])) == 6


def test_seed_rows_are_averaged() -> None:
    import train

    df = pd.DataFrame({
        "Identifier": ["QZQ_l1_sfixed_seed42_m_t", "QZQ_l1_sfixed_seed123_m_t", "clean_v0_seed7_m_t"],
        "model_name": ["m", "m", "m"], "dataset_name": ["t", "t", "t"],
        "seed": [42, 123, 7], "label": ["faulty", "faulty", "correct"],
        "operator_id": ["QZQ", "QZQ", ""],
        "feat_0": [1.0, 3.0, 5.0],
    })
    out = train.average_seeds(df)
    assert len(out) == 2
    assert np.isclose(out.loc[out["label"] == "faulty", "feat_0"].item(), 2.0)
    assert out.loc[out["label"] == "faulty", "seed"].item() == "42,123"
