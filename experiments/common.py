"""Shared helpers for the evaluation scripts in this folder.

Every script reads the DEFault-bench CSVs (``{arch}_dataset.csv``, built
with ``defaultpp-benchmark``) and reuses the training driver in
``defaultplusplus/hierarchical_graph_category_rootcause/train.py`` through
its config hooks, so all experiments share the model, the feature
processing and the grouped cross-validation of the main evaluation.

Contents:
  run_defaultpp          one nested grouped-CV run of DEFault++
  predict_fold           per-row Level 1/2/3 predictions for one outer fold
  score_levels           Level 1/2/3 scores from train.score_levels
  fold_level_scores      per-fold scores averaged over folds
  feature families       the four feature families and the
                         operator-instrumenting measurements
  operator_ids           DEForm operator id of every benchmark row
  severity_levels        low / medium / high setting of every faulty row
  split helpers          leave-one-{model,task,operator}-out, repeated grouped CV
  statistics             paired bootstrap CI, corrected repeated-CV t test,
                         exact sign-flip test, Holm, Benjamini-Hochberg
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parent.parent
PKG = REPO / "defaultplusplus"
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "src"))
sys.path.insert(0, str(PKG / "hierarchical_graph_category_rootcause"))

import train as _train  # noqa: E402
from train import average_seeds, load_data, run_experiment  # noqa: E402,F401
from src.data.feature_processor import apply_processing_in_fold  # noqa: E402,F401
from defaultplusplus.deform import OPERATORS  # noqa: E402
from defaultplusplus.deform.operators import OperatorComponent  # noqa: E402
from defaultplusplus.processing.feature_groups import assign_feature_to_group  # noqa: E402,F401

RESULTS = REPO / "results"
META_COLS = ["Identifier", "arch", "model_name", "dataset_name", "seed",
             "is_faulty", "fault_category", "fault_subcategory", "layer_idx",
             "severity_params", "label", "killed"]
# Columns that the dataset writer emits besides META_COLS and the features.
RUNNER_COLS = ("operator_id", "severity", "p_value")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_meta(arch: str, data: dict | None = None) -> pd.DataFrame:
    """Row metadata of the benchmark CSV, aligned row by row with
    ``load_data(arch)``. ``load_data`` drops surviving mutants and records
    the CSV rows it keeps in ``row_index``. Without ``data`` the same rule
    is applied here."""
    from repo_paths import DATA_ROOT
    df = pd.read_csv(DATA_ROOT / f"{arch}_dataset.csv",
                     usecols=lambda c: c in META_COLS or c in RUNNER_COLS)
    df = average_seeds(df)
    if data is not None and "row_index" in data:
        rows = np.asarray(data["row_index"])
    else:
        faulty = (df["label"].astype(str) == "faulty").to_numpy()
        killed = (df["killed"].fillna(0).astype(int) == 1).to_numpy()
        rows = np.flatnonzero(~(faulty & ~killed))
    return df.iloc[rows].reset_index(drop=True)


def pair_keys(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Model and task of every row, taken from the model-task group keys
    of load_data(), so they follow the same task names as the folds."""
    parts = [g.split("__", 1) for g in data["groups"]]
    return (np.array([p[0] for p in parts]),
            np.array([p[1] if len(p) > 1 else "" for p in parts]))


def subset_features(data: dict, keep: np.ndarray) -> dict:
    """Copy of a load_data() dict that keeps only the columns in ``keep``."""
    out = dict(data)
    out["X"] = data["X"][:, keep]
    out["feature_names"] = [f for f, k in zip(data["feature_names"], keep) if k]
    return out


def subset_rows(data: dict, rows: np.ndarray) -> dict:
    """Copy of a load_data() dict restricted to the given row indices."""
    out = dict(data)
    for key in ("X", "groups", "y_detect", "y_category", "y_rootcause", "row_index"):
        if key in data:
            out[key] = np.asarray(data[key])[rows]
    return out


# ---------------------------------------------------------------------------
# Running DEFault++
# ---------------------------------------------------------------------------

def quick() -> bool:
    """True when DEFAULTPP_QUICK is set (fast code-path check)."""
    return bool(os.environ.get("DEFAULTPP_QUICK"))


def default_config(**overrides) -> dict:
    """Overrides on top of the training driver's configuration
    (``train.load_config``, from configs/base.yaml). Quick mode trains for
    two epochs with two inner folds, and the driver then skips the inner
    grid search."""
    cfg = {"epochs": 2, "patience": 1, "n_inner_folds": 2} if quick() else {}
    cfg.update(overrides)
    return cfg


def run_defaultpp(arch: str, *, use_graph=True, use_sep=True, **config) -> dict:
    """One nested grouped-CV run. ``config`` may hold the train.py hooks
    (data, outer_splits, adjacency_fn, model_hook, fold_callback)."""
    return run_experiment(arch, use_graph=use_graph, use_sep=use_sep,
                          config=default_config(**config))


@torch.no_grad()
def predict_fold(fold: dict, X_te: np.ndarray | None = None) -> dict:
    """Level 1/2/3 predictions for every test row of one outer fold, with
    the scaling of ``train.evaluate_one_fold`` and ``train.predict_levels``.

    Level 2 and Level 3 are produced for every row, so callers can score
    the levels separately (true category given) or as a cascade (a row
    reaches Level 2 only if Level 1 flags it). Level 3 uses the prototype
    classifier of the predicted category, as in the deployed model. A
    category with a single root cause gives its rows that root cause
    (``train.predict_levels`` does this).
    """
    model, scaler, data = fold["model"], fold["scaler"], fold["data"]
    X = fold["X_te"] if X_te is None else X_te
    xs = np.nan_to_num(scaler.transform(np.nan_to_num(X, nan=0.0)), nan=0.0).astype(np.float32)
    pred = _train.predict_levels(model, xs, fold["group_indices"], data)
    return {"det_prob": pred["det_prob"], "det_pred": pred["det_pred"].astype(int),
            "cat_pred": pred["cat_pred"], "rc_pred": pred["rc_pred"],
            "h_groups": pred["h"].cpu().numpy()}


def collect_predictions(fold: dict) -> dict:
    """fold_callback that stores per-row predictions with their row ids."""
    out = predict_fold(fold)
    out.pop("h_groups")
    out["row"] = fold["test_index"]
    return out


def stack_predictions(summary: dict) -> pd.DataFrame:
    """Out-of-fold predictions from ``collect_predictions`` as one table.
    A row tested in several folds (repeated CV) appears once per fold."""
    parts = []
    for i, res in enumerate(summary["fold_callback_results"]):
        df = pd.DataFrame({k: v for k, v in res.items()})
        df["fold"] = i
        parts.append(df)
    return pd.concat(parts).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_levels(data: dict, rows: np.ndarray, det_pred, cat_pred, rc_pred,
                 cascaded: bool = False) -> dict:
    """Level 1/2/3 scores of one set of predictions for the given rows,
    computed by ``train.score_levels``, the function that produces the
    Level 1/2/3 results of the training driver.

    Level 1 is the binary F1 of the faulty class over all rows. Level 2 is
    the macro F1 over the fault categories of the truly faulty rows.
    Level 3 is the macro F1 over the root causes of the truly faulty rows,
    where a row counts as correct only when both its category and its root
    cause are correct. Level-wise (``cascaded=False``) is the default
    evaluation. With ``cascaded=True``, a truly faulty row that
    Level 1 misses is also an error at Levels 2 and 3, on the same
    populations. ``L3_acc_given_correct_category`` is an accuracy and is
    never reported as an F1.
    """
    rows = np.asarray(rows)
    out = _train.score_levels(
        data["y_detect"][rows], data["y_category"][rows], data["y_rootcause"][rows],
        np.asarray(det_pred), np.asarray(cat_pred), np.asarray(rc_pred), cascaded=cascaded,
        category_names=data["category_names"],
        category_to_rootcauses=data["category_to_rootcauses"])
    out["n_rows"] = int(len(rows))
    out["n_faulty"] = int((data["y_detect"][rows] == 1).sum())
    return out


def summary_scores(scores: dict) -> dict:
    """The headline numbers of a ``score_levels`` result."""
    keys = ("n_rows", "n_faulty", "L1_f1", "L1_precision", "L1_recall", "L2_f1",
            "L2_precision", "L2_recall", "L3_f1", "L3_precision", "L3_recall",
            "L3_acc_given_correct_category")
    return {k: scores[k] for k in keys if k in scores}


LEVEL_KEYS = ("L1_f1", "L2_f1", "L3_f1", "L3_acc_given_correct_category")


def fold_level_scores(data: dict, pred: pd.DataFrame, cascaded: bool = False) -> dict:
    """Per-fold ``score_levels`` averaged over folds (the default
    aggregation). ``pred`` holds ``fold``, ``row``, ``det_pred``,
    ``cat_pred`` and ``rc_pred``. Returns the mean, the SD over folds and
    the per-fold values of each level."""
    per = [score_levels(data, p["row"].to_numpy(), p["det_pred"], p["cat_pred"],
                        p["rc_pred"], cascaded=cascaded)
           for _, p in pred.groupby("fold", sort=True)]
    out = {}
    for key in LEVEL_KEYS:
        vals = np.array([s[key] for s in per], dtype=float)
        out[key] = {"mean": float(np.nanmean(vals)), "sd_over_folds": float(np.nanstd(vals)),
                    "folds": vals.tolist()}
    return out


def pooled_level_scores(data: dict, pred: pd.DataFrame, cascaded: bool = False) -> dict:
    """``score_levels`` over all held-out predictions pooled into one set.
    This aggregation differs from the per-fold average and is reported under a
    ``pooled`` label."""
    return summary_scores(score_levels(data, pred["row"].to_numpy(), pred["det_pred"],
                                       pred["cat_pred"], pred["rc_pred"], cascaded=cascaded))


# ---------------------------------------------------------------------------
# Feature families and operator-instrumenting measurements
# ---------------------------------------------------------------------------

# The 21 gradient metric types (C_opt): gradient norm, update
# ratio and update activity of each parameterized component, plus the
# global gradient statistics.
GRADIENT_METRICS = frozenset(
    [f"{m}_{c}" for m in ("grad_norm", "update_ratio", "update_active")
     for c in ("attn", "emb", "ffn", "layernorm", "qkv")]
    + ["grad_norm_total", "grad_noise_scale", "grad_zero_ratio",
       "gradient_explode", "gradient_vanish", "gradient_variance"])
_FAMILY_GROUPS = {
    "layer_internal": {"attention", "score", "ffn_output", "layernorm",
                       "residual_stream", "representation_drift", "qkv_alignment"},
    "behavioral": {"embedding", "positional", "training_dynamics", "output", "cache"},
    "validation": {"validation_perf"},
}
# Measurements that read the effect of specific operators directly:
# padding attention mass (MZM, MIM), QKV update activity (QFG) and
# positional sensitivity (POE).
INSTRUMENTING_METRICS = frozenset(["attention_mass_pad", "update_active_qkv",
                                   "positional_sensitivity"])


def metric_type(name: str) -> str:
    """Metric type of a feature column (the part before the first ``__``)."""
    return name.split("__", 1)[0]


def feature_family(name: str, arch: str | None = None) -> str:
    """Feature family of one feature column."""
    if metric_type(name) in GRADIENT_METRICS:
        return "gradient"
    group = assign_feature_to_group(name)
    for fam, groups in _FAMILY_GROUPS.items():
        if group in groups:
            return fam
    return "behavioral"


def family_mask(feature_names: list[str], arch: str, drop: str) -> np.ndarray:
    """Boolean keep-mask that removes one family or the instrumenting set."""
    if drop == "operator_instrumenting":
        return np.array([metric_type(f) not in INSTRUMENTING_METRICS for f in feature_names])
    return np.array([feature_family(f, arch) != drop for f in feature_names])


# ---------------------------------------------------------------------------
# Operators and severity
# ---------------------------------------------------------------------------

def _faulty_rows(meta: pd.DataFrame) -> np.ndarray:
    if "label" in meta:
        return (meta["label"] == "faulty").to_numpy()
    return (meta["killed"].fillna(0).astype(int) == 1).to_numpy()


def operator_ids(meta: pd.DataFrame) -> np.ndarray:
    """DEForm operator id of every row (``clean`` for correct rows), from
    the ``operator_id`` column the benchmark runner records."""
    if "operator_id" not in meta:
        raise KeyError("the benchmark CSV has no operator_id column")
    ops = meta["operator_id"].fillna("").astype(str).to_numpy()
    return np.where(_faulty_rows(meta), ops, "clean")


_ARCH_COMPONENTS = {OperatorComponent.EMBEDDING, OperatorComponent.FFN,
                    OperatorComponent.LAYERNORM, OperatorComponent.RESIDUAL,
                    OperatorComponent.OUTPUT}


def operator_group(op_id: str) -> str:
    """Operator group of an operator id: ``attention`` (the non-cache
    attention operators), ``kv_cache``, or ``architecture`` (the
    embedding, FFN, LayerNorm, residual and output operators)."""
    op = OPERATORS.get(op_id)
    if op is None:
        return "unknown"
    if op.component == OperatorComponent.KV_CACHE:
        return "kv_cache"
    return "architecture" if op.component in _ARCH_COMPONENTS else "attention"


def severity_levels(meta: pd.DataFrame) -> pd.Series:
    """Severity setting of every faulty row, from the
    ``severity`` column the benchmark runner records: low, medium or high
    for parameterized operators and ``fixed`` for binary ones. Correct
    rows get ``clean``."""
    if "severity" not in meta:
        raise KeyError("the benchmark CSV has no severity column")
    out = meta["severity"].fillna("").astype(str).astype(object)
    out[~_faulty_rows(meta)] = "clean"
    return out


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def leave_one_out_splits(keys: np.ndarray, applies: np.ndarray | None = None,
                         seed: int = 0):
    """One outer fold per distinct key (model, task or operator).

    Without ``applies`` every row with the key is held out. With
    ``applies`` (leave-one-operator-out), only the rows where it is True
    carry a key. The other rows (clean runs) are split evenly across the
    folds, so each clean run is tested once and every test fold has both
    classes, while training keeps most clean runs."""
    def splits(data):
        n = len(keys)
        if applies is None:
            uniq = sorted(set(keys))
            return [(np.where(keys != k)[0], np.where(keys == k)[0]) for k in uniq]
        uniq = sorted(set(keys[applies]))
        rest = np.random.RandomState(seed).permutation(np.where(~applies)[0])
        chunks = np.array_split(rest, len(uniq))
        out = []
        for k, extra in zip(uniq, chunks):
            test = np.zeros(n, dtype=bool)
            test[(keys == k) & applies] = True
            test[extra] = True
            out.append((np.where(~test)[0], np.where(test)[0]))
        return out
    return splits


def repeated_group_splits(n_repeats: int = 10, k: int = 5, seed: int = 0):
    """``n_repeats`` repetitions of k-fold CV over model-task pairs, each
    with a different random assignment of pairs to folds."""
    def splits(data):
        groups = data["groups"]
        uniq = np.array(sorted(set(groups)))
        out = []
        for r in range(n_repeats):
            perm = np.random.RandomState(seed + r).permutation(uniq)
            fold_of = {g: i % k for i, g in enumerate(perm)}
            f = np.array([fold_of[g] for g in groups])
            out += [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]
        return out
    return splits


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def paired_bootstrap_ci(diffs, n_boot: int = 10000, seed: int = 0, level: float = 0.95):
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for start in range(0, n_boot, 1000):  # blocks keep memory small
        stop = min(start + 1000, n_boot)
        means[start:stop] = rng.choice(d, size=(stop - start, len(d)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(d.mean()), float(lo), float(hi)


def corrected_repeated_cv_ttest(diffs, test_frac: float, level: float = 0.95) -> dict:
    """Corrected repeated k-fold CV t test (Nadeau and Bengio 2003, in the
    form of Bouckaert and Frank 2004) on paired per-fold differences.

    Fold scores of repeated CV share training rows, so the plain variance
    of the differences understates their variance. The test inflates it
    by ``1/n + n_test/n_train`` and uses ``n - 1`` degrees of freedom,
    where ``n`` is the number of paired folds and ``test_frac`` the mean
    share of rows in a test fold. Returns the mean difference, the
    corrected t interval and the two-sided p-value."""
    from scipy import stats
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = float(d.mean())
    var = float(d.var(ddof=1)) if n > 1 else 0.0
    se = math.sqrt((1.0 / n + test_frac / (1.0 - test_frac)) * var)
    if se == 0:
        return {"mean": mean, "ci95": [mean, mean], "t": None,
                "p": 1.0 if mean == 0 else 0.0, "df": n - 1}
    t = mean / se
    q = stats.t.ppf(0.5 + level / 2, n - 1)
    return {"mean": mean, "ci95": [mean - q * se, mean + q * se], "t": float(t),
            "p": float(2 * stats.t.sf(abs(t), n - 1)), "df": n - 1}


def sign_flip_pvalue(diffs, alternative: str = "two-sided") -> float:
    """Exact paired sign-flip permutation test on the mean difference.

    Zero differences do not change under a sign flip, so only the nonzero
    differences are enumerated (2^m sign patterns for m nonzero values),
    in blocks that keep memory small."""
    d = np.asarray(diffs, dtype=float)
    nz = d[d != 0]
    m = len(nz)
    if m == 0:
        return 1.0
    if m > 26:
        raise ValueError(f"exact enumeration of 2^{m} sign patterns is too large")
    obs = nz.sum()
    total = 1 << m
    count = 0
    bits = np.arange(m)
    block = 1 << 16
    for start in range(0, total, block):
        codes = np.arange(start, min(start + block, total))[:, None]
        null = (((codes >> bits) & 1) * 2 - 1) @ nz
        if alternative == "greater":
            count += int((null >= obs - 1e-12).sum())
        elif alternative == "less":
            count += int((null <= obs + 1e-12).sum())
        else:
            count += int((np.abs(null) >= abs(obs) - 1e-12).sum())
    return count / total


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def benjamini_hochberg(pvals, q: float = 0.05) -> np.ndarray:
    """Boolean mask of hypotheses rejected by BH at level ``q``."""
    p = np.asarray(pvals, dtype=float)
    if len(p) == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    thresh = q * np.arange(1, len(p) + 1) / len(p)
    passed = p[order] <= thresh
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    mask = np.zeros(len(p), dtype=bool)
    mask[order[:k]] = True
    return mask


def save(obj, name: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist()
                               if hasattr(o, "tolist") else str(o)))
    print(f"saved {path}")
    return path
