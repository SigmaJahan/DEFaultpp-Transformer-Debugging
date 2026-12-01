"""Training and nested cross-validation driver for DEFault++.

Objective:

    L = L_detect + alpha * L_cat + lambda_rc * L_rc + L_sep
    L_sep = beta * L_ctr + gamma * L_pm

Protocol per outer fold:

  - Outer loop: 5-fold GroupKFold over model-task pairs.
  - Inner loop: StratifiedGroupKFold over the model-task pairs of the
    outer training rows. Feature processing is fit on each inner training
    fold. For every point of the hyperparameter grid (number of
    message-passing rounds in {1, ..., 5}) a model is trained on each inner
    training fold with early stopping on its inner validation fold, and
    the grid point with the best mean inner score is selected.
  - Refit: with the selected configuration, a model is trained on the
    outer training rows, holding out one inner group fold as the
    validation split for early stopping. It is then evaluated on the
    outer test fold.
  - Training: Adam (lr 1e-3, weight decay 1e-4), batch size 256, up to
    150 epochs, early stopping on the validation split with patience
    counted in epochs. The model-selection score is the mean of the
    Level 1, Level 2 and Level 3 F1 on the validation split.
  - One StandardScaler is fit on the training rows of each fold and
    transforms its training rows, its validation rows, the rows used for
    the prototypes and the test rows.
  - L_detect is unweighted because faulty and correct runs are balanced by
    construction. L_cat and L_rc use inverse-frequency class weights
    computed on the training rows.
  - L_pm uses the training-set prototypes (mean group embedding per root
    cause), recomputed from the
    training rows after every epoch.

Variants:

  full      FPG message passing and the separation loss
  -FPG      no message passing, every other part unchanged
  -Sep      separation loss removed (beta = gamma = 0)
  -FPG-Sep  feature-group encoders, shared projection and prediction heads only

Experiment hooks (config keys, used by the scripts in ../../experiments):

  data           preloaded dict in the format of load_data().
  outer_splits   callable(data) -> list of (train_idx, test_idx); replaces
                 the default 5-fold GroupKFold over model-task pairs.
  adjacency_fn   callable(arch, group_names, X_train, group_indices) ->
                 (G, G) array; replaces the binary FPG adjacency (rewired,
                 random, weighted graphs). X_train holds the processed rows
                 the model is fit on. The returned matrix is used as given.
  model_hook     callable(model) -> model; applied after construction.
  fold_callback  callable(fold=dict) called after each outer fold with the
                 refit model, its scaler, the processed train and test
                 matrices, the group indices and the outer indices. Its
                 return value is kept in summary["fold_callback_results"].

Hyperparameter search switch: the grid comes from ``hparam_grid`` in
configs/base.yaml. Setting ``tune_hyperparameters: False`` in the config,
or the environment variable DEFAULTPP_QUICK, uses a one-point grid at the
default values and skips the inner loop.

Usage:
    python hierarchical_graph_category_rootcause/train.py --arch encoder
    python hierarchical_graph_category_rootcause/train.py --arch decoder --no-fpg --no-sep
"""
import argparse
import itertools
import json
import os
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import CONFIGS_ROOT, DATA_ROOT, RESULTS_ROOT

from src.data.feature_processor import apply_processing_in_fold
from src.data.fundamental_fpg import fundamental_to_feature_group_adjacency
from defaultplusplus.deform import root_cause_label_space

from model import HierarchicalDiagnosisModel
from losses import hierarchical_loss, inverse_frequency_weights

DATA_DIR = DATA_ROOT
RESULTS_DIR = RESULTS_ROOT / "hierarchical_graph_category_rootcause"

VARIANT_NAMES = {(True, True): "full", (False, True): "-FPG",
                 (True, False): "-Sep", (False, False): "-FPG-Sep"}
VARIANT_FILE_SLUGS = {"full": "full", "-FPG": "no_fpg", "-Sep": "no_sep",
                      "-FPG-Sep": "no_fpg_no_sep"}

META_COLS = ["Identifier", "arch", "model_name", "dataset_name", "seed",
             "is_faulty", "fault_category", "fault_subcategory", "layer_idx",
             "severity_params", "label", "killed"]


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def variant_name(use_graph, use_sep):
    """Display name of an ablation variant: full, -FPG, -Sep or -FPG-Sep."""
    return VARIANT_NAMES[(bool(use_graph), bool(use_sep))]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _base_yaml():
    import yaml
    return yaml.safe_load((CONFIGS_ROOT / "base.yaml").read_text())


def load_config():
    """Flat training config from configs/base.yaml (model, training and cv keys)."""
    base = _base_yaml()
    cv = base.get("cv", {})
    cfg = {**base.get("model", {}), **base.get("training", {})}
    cfg["n_outer_folds"] = cv.get("n_splits", 5)
    cfg["n_inner_folds"] = cv.get("n_inner_folds", 5)
    cfg["seed"] = base.get("seed", 42)
    cfg["lr"] = float(cfg.get("lr", 1e-3))
    cfg["weight_decay"] = float(cfg.get("weight_decay", 1e-4))
    return cfg


def hyperparameter_grid(config, use_graph=True):
    """List of config overrides searched in the inner loop.

    The grid is ``config["hparam_grid"]``. The number of message-passing
    rounds is dropped from it for the -FPG variants, which have no message
    passing. A one-point grid (no overrides) is returned when
    ``tune_hyperparameters`` is False or DEFAULTPP_QUICK is set.
    """
    if os.environ.get("DEFAULTPP_QUICK") or not config.get("tune_hyperparameters", True):
        return [{}]
    grid = dict(config.get("hparam_grid") or {})
    if not use_graph:
        grid.pop("n_message_passing", None)
    if not grid:
        return [{}]
    keys = sorted(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def validate_label_space(arch, category_to_rootcauses):
    """Compare the root causes in the data with the DEForm taxonomy.

    The taxonomy has 40 root causes across 11 categories for encoders and
    45 across 12 categories for decoders (``deform.root_cause_label_space``).
    Pairs missing from the data and pairs outside the taxonomy are printed.
    """
    def _norm(s):
        return str(s).strip().lower().replace(" ", "_").replace("-", "_")

    taxonomy = {comp.value: set(rcs) for comp, rcs in root_cause_label_space(arch).items()}
    tax_pairs = {(_norm(c), _norm(r)) for c, rcs in taxonomy.items() for r in rcs}
    data_pairs = {(_norm(c), _norm(r)) for c, pairs in category_to_rootcauses.items()
                  for _, r in pairs}
    missing = sorted(tax_pairs - data_pairs)
    unexpected = sorted(data_pairs - tax_pairs)

    print(f"  Label space ({arch}): {len(data_pairs & tax_pairs)}/{len(tax_pairs)} taxonomy "
          f"root causes present across {len(category_to_rootcauses)} categories "
          f"(taxonomy: {len(taxonomy)})")
    if missing:
        print(f"  [warn] {len(missing)} taxonomy root cause(s) absent from the data: "
              + ", ".join(f"{c}/{r}" for c, r in missing[:8]) + (" ..." if len(missing) > 8 else ""))
    if unexpected:
        print(f"  [warn] {len(unexpected)} root cause(s) in the data are outside the taxonomy: "
              + ", ".join(f"{c}/{r}" for c, r in unexpected[:8]) + (" ..." if len(unexpected) > 8 else ""))
    return {"expected_root_causes": len(tax_pairs),
            "discovered_root_causes": len(data_pairs & tax_pairs),
            "missing": missing, "unexpected": unexpected}


# Columns the dataset writer emits next to META_COLS and the labels.
RECORD_COLS = ("operator_id", "severity", "p_value")


def average_seeds(df):
    """Average the rows of one configuration over its seeds.

    Rows are matched on the Identifier with its ``_seed<n>`` part removed.
    Feature columns are averaged and the label columns of the first row
    are kept. Row order follows the first row of each configuration.
    """
    key = df["Identifier"].astype(str).str.replace(r"_seed\d+", "", regex=True)
    if key.is_unique:
        return df
    feature_cols = [c for c in df.columns if c not in META_COLS
                    and c not in RECORD_COLS]
    grouped = df.groupby(key, sort=False)
    out = grouped.first()
    out[feature_cols] = grouped[feature_cols].mean()
    out["Identifier"] = out.index
    out["seed"] = grouped["seed"].agg(lambda s: ",".join(map(str, s)))
    print(f"  Seeds averaged: {len(df)} rows -> {len(out)} configurations")
    return out.reset_index(drop=True)


def load_data(arch):
    """Load DEFault-bench rows and their Level 1, 2 and 3 labels.

    Faulty runs are killed mutants (label "faulty", killed = 1). Surviving
    mutants are not part of the benchmark, so a row labeled
    faulty with killed = 0 is dropped. Correct runs are the clean runs and
    clean variants (label "correct").

    Root causes are indexed by (category, root cause) pairs, so a root-cause
    name shared by two categories gives two classes.

    Groups are the model-task pairs named by ``cv.group_key`` in
    configs/base.yaml, built from the ``model_name`` and ``dataset_name``
    values the benchmark CLI writes.

    Each configuration is one example. Rows of the same configuration
    under different seeds (the same Identifier apart from its
    ``_seed<n>`` part) are averaged into one row. The
    benchmark runner already writes one averaged row per configuration.
    """
    df = average_seeds(pd.read_csv(DATA_DIR / f"{arch}_dataset.csv"))
    n_raw = len(df)

    if "label" in df:
        is_faulty = (df["label"].astype(str) == "faulty").to_numpy()
    else:
        is_faulty = (df["is_faulty"].fillna(0).astype(int) == 1).to_numpy()
    killed = (df["killed"].fillna(0).astype(int) == 1).to_numpy()
    survivors = is_faulty & ~killed
    keep = ~survivors
    print(f"  Rows: {n_raw}; surviving mutants dropped: {int(survivors.sum())}")
    row_index = np.flatnonzero(keep)
    df = df.loc[keep].reset_index(drop=True)
    faulty = is_faulty[keep]

    feature_cols = [c for c in df.columns if c not in META_COLS
                    and c not in RECORD_COLS]
    X = df[feature_cols].to_numpy(dtype=np.float32)

    group_key = _base_yaml().get("cv", {}).get("group_key", ["model_name", "dataset_name"])
    groups = df[group_key].astype(str).agg("__".join, axis=1).to_numpy()
    print(f"  Groups ({'+'.join(group_key)}): {len(set(groups))}")

    y_detect = faulty.astype(np.int64)
    n_faulty = int(y_detect.sum())
    print(f"  Labels: {len(df) - n_faulty} correct, {n_faulty} faulty")

    cats = df["fault_category"].astype(str).to_numpy()
    subs = df["fault_subcategory"].to_numpy()
    category_names = sorted(set(cats[faulty]))
    cat2idx = {c: i for i, c in enumerate(category_names)}
    pairs = sorted({(cats[i], subs[i]) for i in np.flatnonzero(faulty) if pd.notna(subs[i])})
    pair2idx = {p: i for i, p in enumerate(pairs)}

    y_category = np.full(len(df), -1, dtype=np.int64)
    y_rootcause = np.full(len(df), -1, dtype=np.int64)
    for i in np.flatnonzero(faulty):
        y_category[i] = cat2idx[cats[i]]
        y_rootcause[i] = pair2idx.get((cats[i], subs[i]), -1)

    category_to_rootcauses, rootcause_local_labels = {}, {}
    for cat in category_names:
        members = [(pair2idx[p], p[1]) for p in pairs if p[0] == cat]
        category_to_rootcauses[cat] = members
        rootcause_local_labels[cat] = {gi: li for li, (gi, _) in enumerate(members)}

    return {
        "X": X,
        "groups": groups,
        "feature_names": feature_cols,
        "row_index": row_index,
        "y_detect": y_detect,
        "y_category": y_category,
        "y_rootcause": y_rootcause,
        "category_names": category_names,
        "rootcause_names": [p[1] for p in pairs],
        "category_to_rootcauses": category_to_rootcauses,
        "rootcause_local_labels": rootcause_local_labels,
        "n_categories": len(category_names),
        "category_sizes": {c: len(m) for c, m in category_to_rootcauses.items()},
        "label_space_report": validate_label_space(arch, category_to_rootcauses),
    }


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def build_adjacency(arch, group_names):
    """Binary group-level FPG adjacency with self-loops for the active groups.

    An entry is 1 when the FPG has an edge from the source group to the
    target group. Self-loops are added after binarization.
    The message-passing layer divides each row by its sum.
    """
    fpg_groups, fpg_adj, _ = fundamental_to_feature_group_adjacency(arch)
    fpg_idx = {g: i for i, g in enumerate(fpg_groups)}
    n = len(group_names)
    adj = np.zeros((n, n), dtype=np.float32)
    for i, gi in enumerate(group_names):
        for j, gj in enumerate(group_names):
            if gi in fpg_idx and gj in fpg_idx:
                adj[i, j] = 1.0 if fpg_adj[fpg_idx[gi], fpg_idx[gj]] > 0 else 0.0
    np.fill_diagonal(adj, 1.0)
    return adj


def build_model(arch, group_dims, group_names, n_categories, category_sizes,
                config, use_graph=True, X_train=None, group_indices=None):
    """Construct the diagnostic model. Without the FPG (-FPG, -FPG-Sep) the
    model keeps the group encoders, projection and heads and has no
    message passing."""
    adjacency = None
    if use_graph:
        if config.get("adjacency_fn") is not None:
            adjacency = np.asarray(
                config["adjacency_fn"](arch, group_names, X_train, group_indices),
                dtype=np.float32)
        else:
            adjacency = build_adjacency(arch, group_names)

    model = HierarchicalDiagnosisModel(
        group_dims=group_dims,
        adjacency=adjacency,
        hidden_dim=config.get("group_hidden_dim", 32),
        embedding_dim=config.get("embedding_dim", 64),
        n_message_passing=config.get("n_message_passing", 3),
        dropout=config.get("dropout", 0.1),
        n_categories=n_categories,
        category_sizes=category_sizes,
        group_names=group_names,
    )
    if config.get("model_hook") is not None:
        model = config["model_hook"](model)
    return model


# ---------------------------------------------------------------------------
# Prototypes, prediction and scoring
# ---------------------------------------------------------------------------

@torch.no_grad()
def refresh_prototypes(model, X_scaled, y_detect, y_category, y_rootcause,
                       group_indices, category_names, rootcause_local_labels):
    """Recompute the training-set prototypes (mean group embedding per root cause) from scaled training rows."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    _, h = model.encode(torch.from_numpy(X_scaled).float().to(device), group_indices)
    model._prototypes = {}
    for cat_idx, cat_name in enumerate(category_names):
        local_map = rootcause_local_labels.get(cat_name, {})
        rows = [i for i in np.flatnonzero((y_detect == 1) & (y_category == cat_idx))
                if int(y_rootcause[i]) in local_map]
        if len(rows) < 2:
            continue
        y_local = torch.tensor([local_map[int(y_rootcause[i])] for i in rows],
                               dtype=torch.long, device=device)
        model.compute_prototypes(h[rows], y_local, cat_name)
    model.train(was_training)


@torch.no_grad()
def predict_levels(model, X_scaled, group_indices, data):
    """Level 1, 2 and 3 predictions for every row.

    Level 3 is the nearest prototype within the predicted category c_hat,
    mapped to its global root-cause index. A category with a single root
    cause gets that root cause. A category with several root causes and
    no prototypes gets -1.
    """
    device = next(model.parameters()).device
    model.eval()
    z, h = model.encode(torch.from_numpy(X_scaled).float().to(device), group_indices)
    det_logits = model.detect(z)
    cat_logits = model.categorize(z)
    det_prob = torch.softmax(det_logits, -1)[:, 1].cpu().numpy()
    cat_prob = torch.softmax(cat_logits, -1).cpu().numpy()
    cat_pred = cat_prob.argmax(-1)
    rc_pred = np.full(len(X_scaled), -1, dtype=np.int64)
    rc_local = np.full(len(X_scaled), -1, dtype=np.int64)
    for ci, cat in enumerate(data["category_names"]):
        rows = np.flatnonzero(cat_pred == ci)
        if len(rows) == 0:
            continue
        globals_ = [gi for gi, _ in data["category_to_rootcauses"][cat]]
        if len(globals_) == 1:
            rc_local[rows] = 0
            rc_pred[rows] = globals_[0]
            continue
        local, _, _ = model.diagnose_proto(h[rows], cat)
        if local is None:
            continue
        local = local.cpu().numpy()
        rc_local[rows] = local
        rc_pred[rows] = [globals_[li] for li in local]
    return {"z": z, "h": h, "det_prob": det_prob,
            "det_pred": det_logits.argmax(-1).cpu().numpy(),
            "cat_prob": cat_prob, "cat_pred": cat_pred,
            "rc_pred": rc_pred, "rc_local": rc_local}


def score_levels(y_detect, y_category, y_rootcause, det_pred, cat_pred, rc_pred,
                 cascaded=False, category_names=None, category_to_rootcauses=None):
    """Level 1, 2 and 3 precision, recall and F1.

    Level 1: binary scores (faulty = positive class) over all rows.
    Level 2: macro scores over the fault categories present among the truly
             faulty rows, computed on those rows.
    Level 3: macro scores over the root causes present among the truly
             faulty rows. A row counts as correct only when both its
             category and its root cause are correct, so a row with a wrong
             category is an error for its true root cause and adds no
             prediction to any root-cause class.

    With ``cascaded=True`` a truly faulty row that Level 1
    marks as correct is also an error at Levels 2 and 3.

    Args:
        y_detect, y_category, y_rootcause: true labels (category and root
            cause are -1 for correct rows; root causes are global indices).
        det_pred, cat_pred, rc_pred: predictions for every row (rc_pred is
            the global root-cause index from the predicted category).
        category_names: optional names, used as keys of the per-category
            results.
        category_to_rootcauses: optional load_data() mapping, used for the
            per-family and per-root-cause Level 3 results.

    Returns:
        dict with L1_f1, L1_precision, L1_recall, L2_f1, L2_precision,
        L2_recall, L2_per_category (name -> f1/precision/recall), L3_f1,
        L3_precision, L3_recall, L3_per_family (category -> mean F1 over
        its root causes), L3_per_rootcause ("category/root cause" ->
        f1/precision/recall) and L3_acc_given_correct_category.
    """
    y_detect, y_category, y_rootcause = map(np.asarray, (y_detect, y_category, y_rootcause))
    det_pred, cat_pred, rc_pred = map(np.asarray, (det_pred, cat_pred, rc_pred))
    out = {
        "L1_f1": float(f1_score(y_detect, det_pred, zero_division=0)),
        "L1_precision": float(precision_score(y_detect, det_pred, zero_division=0)),
        "L1_recall": float(recall_score(y_detect, det_pred, zero_division=0)),
    }
    f = y_detect == 1
    empty = {"L2_f1": 0.0, "L2_precision": 0.0, "L2_recall": 0.0, "L2_per_category": {},
             "L3_f1": 0.0, "L3_precision": 0.0, "L3_recall": 0.0, "L3_per_family": {},
             "L3_per_rootcause": {}, "L3_acc_given_correct_category": float("nan")}
    if not f.any():
        out.update(empty)
        return out

    y_cat, y_rc = y_category[f], y_rootcause[f]
    cat_p, rc_p = cat_pred[f].copy(), rc_pred[f].copy()
    if cascaded:
        missed = det_pred[f] == 0
        cat_p[missed] = -1
        rc_p[missed] = -1
    rc_p[cat_p != y_cat] = -1

    cats = sorted(set(y_cat.tolist()))
    kw = dict(labels=cats, zero_division=0)
    out["L2_f1"] = float(f1_score(y_cat, cat_p, average="macro", **kw))
    out["L2_precision"] = float(precision_score(y_cat, cat_p, average="macro", **kw))
    out["L2_recall"] = float(recall_score(y_cat, cat_p, average="macro", **kw))
    c_f1 = f1_score(y_cat, cat_p, average=None, **kw)
    c_p = precision_score(y_cat, cat_p, average=None, **kw)
    c_r = recall_score(y_cat, cat_p, average=None, **kw)
    out["L2_per_category"] = {
        (category_names[c] if category_names else int(c)):
            {"f1": float(c_f1[k]), "precision": float(c_p[k]), "recall": float(c_r[k])}
        for k, c in enumerate(cats)}

    rcs = sorted(set(y_rc.tolist()) - {-1})
    kw = dict(labels=rcs, zero_division=0)
    out["L3_f1"] = float(f1_score(y_rc, rc_p, average="macro", **kw))
    out["L3_precision"] = float(precision_score(y_rc, rc_p, average="macro", **kw))
    out["L3_recall"] = float(recall_score(y_rc, rc_p, average="macro", **kw))
    ok = cat_p == y_cat
    out["L3_acc_given_correct_category"] = (float((rc_p[ok] == y_rc[ok]).mean())
                                            if ok.any() else float("nan"))

    out["L3_per_family"], out["L3_per_rootcause"] = {}, {}
    if category_to_rootcauses:
        r_f1 = dict(zip(rcs, f1_score(y_rc, rc_p, average=None, **kw)))
        r_p = dict(zip(rcs, precision_score(y_rc, rc_p, average=None, **kw)))
        r_r = dict(zip(rcs, recall_score(y_rc, rc_p, average=None, **kw)))
        for cat, members in category_to_rootcauses.items():
            present = [(gi, name) for gi, name in members if gi in r_f1]
            if not present:
                continue
            out["L3_per_family"][cat] = float(np.mean([r_f1[gi] for gi, _ in present]))
            for gi, name in present:
                out["L3_per_rootcause"][f"{cat}/{name}"] = {
                    "family": cat, "root_cause": name, "f1": float(r_f1[gi]),
                    "precision": float(r_p[gi]), "recall": float(r_r[gi])}
    return out


def selection_score(scores):
    """Model-selection score: mean of the Level 1, 2 and 3 F1."""
    return (scores["L1_f1"] + scores["L2_f1"] + scores["L3_f1"]) / 3.0


@torch.no_grad()
def prototype_diagnostics(model, pred, y_detect, data):
    """Prototype statistics on truly faulty rows routed by c_hat.

    Returns the agreement between the prototype classifier and the
    supervised root-cause head, the mean distance gap between the nearest
    and second-nearest prototype, and the normalized entropy and active
    count of prototype assignments per category.
    """
    z, h, cat_pred = pred["z"], pred["h"], pred["cat_pred"]
    agree, gaps, entropies, active = [], [], [], []
    for ci, cat in enumerate(data["category_names"]):
        rows = np.flatnonzero((y_detect == 1) & (cat_pred == ci))
        if len(rows) == 0:
            continue
        local, dist, _ = model.diagnose_proto(h[rows], cat)
        if local is None:
            continue
        local = local.cpu().numpy()
        logits = model.diagnose(z[rows], cat)
        if logits is not None:
            agree.extend((logits.argmax(-1).cpu().numpy() == local).tolist())
        srt = torch.sort(dist, dim=1).values.cpu().numpy()
        gaps.extend((srt[:, 1] - srt[:, 0]).tolist())
        n_rc = dist.shape[1]
        counts = np.bincount(local, minlength=n_rc).astype(np.float64)
        p = counts / counts.sum()
        nz = p > 0
        entropies.append(float(-(p[nz] * np.log(p[nz])).sum() / np.log(n_rc)))
        active.append(float((counts > 0).sum()))
    return {"ce_proto_agreement": float(np.mean(agree)) if agree else 0.0,
            "mean_margin": float(np.mean(gaps)) if gaps else 0.0,
            "mean_entropy": float(np.mean(entropies)) if entropies else 0.0,
            "mean_active_count": float(np.mean(active)) if active else 0.0}


def snapshot_prototypes(model):
    """Flattened prototype tensors for plotting."""
    return {cat: p.detach().cpu().reshape(p.shape[0], -1).numpy()
            for cat, p in model._prototypes.items()}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _class_weights(y_det, y_cat, y_rc, data):
    """Inverse-frequency weights for L_cat and for each category's L_rc."""
    faulty = y_det == 1
    cat_w = inverse_frequency_weights(y_cat[faulty], data["n_categories"])
    rc_w = {}
    for ci, cat in enumerate(data["category_names"]):
        local_map = data["rootcause_local_labels"].get(cat, {})
        labels = [local_map[int(r)] for r in y_rc[faulty & (y_cat == ci)] if int(r) in local_map]
        if labels and data["category_sizes"].get(cat, 0) >= 2:
            rc_w[cat] = inverse_frequency_weights(labels, data["category_sizes"][cat])
    return cat_w, rc_w


def train_one_fold(model, X_fit, y_det_fit, y_cat_fit, y_rc_fit,
                   X_val, y_det_val, y_cat_val, y_rc_val,
                   group_indices, data, config, use_sep=True):
    """Train one model with early stopping on a validation split.

    The scaler is fit on ``X_fit`` and transforms the training rows, the
    validation rows and, through the returned scaler, the test rows. The
    prototypes stored on the returned model are computed from ``X_fit``
    with the weights of the best validation epoch.

    Returns (scaler, training_curves).
    """
    device = next(model.parameters()).device
    category_names = data["category_names"]
    rc_local = data["rootcause_local_labels"]

    scaler = StandardScaler()
    X_fit_s = np.nan_to_num(scaler.fit_transform(np.nan_to_num(X_fit, nan=0.0)),
                            nan=0.0).astype(np.float32)
    X_val_s = np.nan_to_num(scaler.transform(np.nan_to_num(X_val, nan=0.0)),
                            nan=0.0).astype(np.float32)
    cat_w, rc_w = _class_weights(y_det_fit, y_cat_fit, y_rc_fit, data)

    opt = optim.Adam(model.parameters(), lr=float(config.get("lr", 1e-3)),
                     weight_decay=float(config.get("weight_decay", 1e-4)))
    epochs = int(config.get("epochs", 150))
    bs = int(config.get("batch_size", 256))
    patience = int(config.get("patience", 20))
    loss_kw = dict(alpha=config.get("alpha", 1.0), lambda_rc=config.get("lambda_rc", 1.0),
                   beta=config.get("beta", 0.5) if use_sep else 0.0,
                   gamma=config.get("gamma", 0.3) if use_sep else 0.0,
                   temperature=config.get("temperature", 0.1),
                   proto_temperature=config.get("proto_temperature", 0.1),
                   category_weights=cat_w, rootcause_weights=rc_w)

    def _refresh():
        refresh_prototypes(model, X_fit_s, y_det_fit, y_cat_fit, y_rc_fit,
                           group_indices, category_names, rc_local)

    curves = {k: [] for k in (
        "epochs", "train_loss", "val_loss", "val_metric", "val_det_f1", "val_cat_f1",
        "val_rc_proto_f1", "val_ce_proto_agreement", "val_proto_margin",
        "val_proto_utilization_entropy", "val_proto_active_count",
        "loss_detect", "loss_category", "loss_rootcause",
        "loss_contrastive", "loss_prototype", "loss_separation")}
    embedding_snapshots = []
    snapshot_interval = max(epochs // 5, 10)
    best = {"score": -1.0, "state": None, "epoch": 0}

    _refresh()
    for epoch in range(epochs):
        model.train()
        perm = np.random.permutation(len(X_fit_s))
        sums = dict.fromkeys(("total", "detection", "category", "rootcause",
                              "contrastive", "prototype", "separation"), 0.0)
        n_batches = 0
        for start in range(0, len(perm), bs):
            idx = perm[start:start + bs]
            z, h = model.encode(torch.from_numpy(X_fit_s[idx]).to(device), group_indices)
            loss, parts = hierarchical_loss(
                model, z, h,
                torch.from_numpy(y_det_fit[idx]).long().to(device),
                torch.from_numpy(y_cat_fit[idx]).long().to(device),
                torch.from_numpy(y_rc_fit[idx]).long().to(device),
                category_names, rc_local, **loss_kw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k in sums:
                sums[k] += parts[k]
            n_batches += 1

        # Prototypes from the training rows with this epoch's weights. They
        # score the validation split and serve L_pm in the next epoch.
        _refresh()
        pred = predict_levels(model, X_val_s, group_indices, data)
        scores = score_levels(y_det_val, y_cat_val, y_rc_val, pred["det_pred"],
                              pred["cat_pred"], pred["rc_pred"])
        score = selection_score(scores)
        with torch.no_grad():
            val_loss, _ = hierarchical_loss(
                model, pred["z"], pred["h"],
                torch.from_numpy(y_det_val).long().to(device),
                torch.from_numpy(y_cat_val).long().to(device),
                torch.from_numpy(y_rc_val).long().to(device),
                category_names, rc_local, **loss_kw)
        diag = prototype_diagnostics(model, pred, y_det_val, data)

        nb = max(n_batches, 1)
        curves["epochs"].append(epoch + 1)
        curves["train_loss"].append(sums["total"] / nb)
        curves["val_loss"].append(float(val_loss.item()))
        curves["val_metric"].append(score)
        curves["val_det_f1"].append(scores["L1_f1"])
        curves["val_cat_f1"].append(scores["L2_f1"])
        curves["val_rc_proto_f1"].append(scores["L3_f1"])
        curves["val_ce_proto_agreement"].append(diag["ce_proto_agreement"])
        curves["val_proto_margin"].append(diag["mean_margin"])
        curves["val_proto_utilization_entropy"].append(diag["mean_entropy"])
        curves["val_proto_active_count"].append(diag["mean_active_count"])
        for key, part in (("loss_detect", "detection"), ("loss_category", "category"),
                          ("loss_rootcause", "rootcause"), ("loss_contrastive", "contrastive"),
                          ("loss_prototype", "prototype"), ("loss_separation", "separation")):
            curves[key].append(sums[part] / nb)

        faulty_v = y_det_val == 1
        if (epoch == 0 or (epoch + 1) % snapshot_interval == 0) and faulty_v.sum() > 20:
            embedding_snapshots.append({
                "epoch": epoch + 1,
                "embeddings": pred["z"][faulty_v].cpu().numpy(),
                "categories": y_cat_val[faulty_v],
                "prototypes": snapshot_prototypes(model),
            })

        if score > best["score"]:
            best = {"score": score, "state": deepcopy(model.state_dict()), "epoch": epoch + 1}
        elif epoch + 1 - best["epoch"] >= patience:
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    _refresh()

    curves["embedding_snapshots"] = embedding_snapshots
    curves["best_val_metric"] = float(best["score"])
    curves["best_epoch"] = int(best["epoch"])
    return scaler, curves


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def collect_proto_eval_artifacts(model, pred, y_det, y_cat, y_rc, data, seed=42):
    """Prototype artifacts for the prototype analyses and the figures.

    Truly faulty test rows are routed by their predicted category c_hat.
    In the group ablation, for each row the predicted
    prototype r_hat and the nearest alternative r_tilde are fixed, and
    removing a set S of groups removes their d_g terms from both
    distances. The gap then falls by sum_{g in S} Delta_g. ``top_drop`` is
    that fall for the two highest-ranked groups and ``random_drop`` for
    two random groups.
    """
    rng = np.random.RandomState(seed)
    h, cat_pred, cat_prob = pred["h"], pred["cat_pred"], pred["cat_prob"]
    category_names = data["category_names"]
    artifacts = {
        "assignment_matrices": {}, "separation_matrices": {},
        "utilization_by_family": {}, "group_ablation_faithfulness": {},
        "case_panels": [], "category_conditioned_routes": {},
        "rc_group_embeddings": {}, "rc_group_labels": {},
        "prototype_snapshots_final": snapshot_prototypes(model),
    }
    for ci, cat in enumerate(category_names):
        rows = np.flatnonzero((y_det == 1) & (cat_pred == ci))
        if len(rows) == 0 or cat not in model._prototypes:
            continue
        local_map = data["rootcause_local_labels"][cat]
        names = [name for _, name in data["category_to_rootcauses"][cat]]
        local, dist, gd = model.diagnose_proto(h[rows], cat)
        local, dist, gd = local.cpu().numpy(), dist.cpu().numpy(), gd.cpu().numpy()
        n_rc, n_groups = dist.shape[1], gd.shape[2]
        right_cat = y_cat[rows] == ci
        y_local = np.array([local_map.get(int(r), -1) for r in y_rc[rows]])

        if right_cat.any():
            assign = np.zeros((n_rc, n_rc), dtype=np.float32)
            for t, p in zip(y_local[right_cat], local[right_cat]):
                assign[t, p] += 1
            sums = assign.sum(axis=1, keepdims=True)
            sums[sums == 0] = 1.0
            artifacts["assignment_matrices"][cat] = assign / sums
            artifacts["rc_group_embeddings"][cat] = h[rows[right_cat]].cpu().reshape(
                int(right_cat.sum()), -1).numpy()
            artifacts["rc_group_labels"][cat] = y_local[right_cat]

        protos = model._prototypes[cat].cpu().reshape(n_rc, -1).numpy()
        artifacts["separation_matrices"][cat] = np.sqrt(
            ((protos[:, None, :] - protos[None, :, :]) ** 2).sum(axis=-1))
        counts = np.bincount(local, minlength=n_rc).astype(np.float64)
        p = counts / counts.sum()
        nz = p > 0
        artifacts["utilization_by_family"][cat] = {
            "entropy": float(-(p[nz] * np.log(p[nz])).sum() / np.log(max(n_rc, 2))),
            "active_count": float((counts > 0).sum()), "counts": counts.tolist()}

        gaps, top_drops, rand_drops = [], [], []
        best_case = None
        for k in range(len(rows)):
            order = np.argsort(dist[k])
            r_hat, r_alt = int(order[0]), int(order[1])
            gap = float(dist[k, r_alt] - dist[k, r_hat])
            delta = gd[k, r_alt] - gd[k, r_hat]
            top = np.argsort(-delta)[:2]
            rand = rng.choice(n_groups, size=len(top), replace=False)
            gaps.append(gap)
            top_drops.append(float(delta[top].sum()))
            rand_drops.append(float(delta[rand].sum()))

            if not right_cat[k]:
                continue
            prefer = (bool(local[k] == y_local[k]), gap)
            if best_case is not None and prefer <= best_case["score"]:
                continue
            pos = np.clip(delta, 0.0, None)
            w = pos / pos.sum() if pos.sum() > 1e-12 else np.full(n_groups, 1.0 / n_groups)
            top2 = np.argsort(-cat_prob[rows[k]])[:2]
            best_case = {
                "score": prefer, "category_name": cat, "sample_index": int(rows[k]),
                "true_root_cause_idx": int(y_local[k]),
                "true_root_cause_name": names[y_local[k]],
                "pred_root_cause_idx": r_hat, "pred_root_cause_name": names[r_hat],
                "runnerup_root_cause_idx": r_alt, "runnerup_root_cause_name": names[r_alt],
                "margin": gap,
                "top3": [{"root_cause_idx": int(i), "root_cause_name": names[int(i)],
                          "distance": float(dist[k, i])} for i in order[:3]],
                "category_top2": [{"category_idx": int(i), "category_name": category_names[int(i)],
                                   "prob": float(cat_prob[rows[k], i])} for i in top2],
                "group_contributions": w.tolist(),
                "group_margin_delta": delta.tolist(),
            }

        artifacts["group_ablation_faithfulness"][cat] = {
            "top_drop": float(np.mean(top_drops)),
            "random_drop": float(np.mean(rand_drops)),
            "mean_margin": float(np.mean(gaps)),
            "n": len(rows),
        }
        if best_case is not None:
            best_case.pop("score")
            artifacts["case_panels"].append(best_case)
            artifacts["category_conditioned_routes"][cat] = best_case
    return artifacts


def evaluate_one_fold(model, scaler, X_te, y_det_te, y_cat_te, y_rc_te,
                      group_indices, data):
    """Level 1, 2 and 3 scores on one outer test fold plus plot artifacts.

    Levels are scored separately (see score_levels). The cascaded
    Level 2 and Level 3 F1 are also computed.
    Feature-group explanations are computed for truly faulty rows within
    their predicted category.
    """
    X_te_s = np.nan_to_num(scaler.transform(np.nan_to_num(X_te, nan=0.0)),
                           nan=0.0).astype(np.float32)
    pred = predict_levels(model, X_te_s, group_indices, data)
    names, c2r = data["category_names"], data["category_to_rootcauses"]
    s = score_levels(y_det_te, y_cat_te, y_rc_te, pred["det_pred"], pred["cat_pred"],
                     pred["rc_pred"], category_names=names, category_to_rootcauses=c2r)
    sc = score_levels(y_det_te, y_cat_te, y_rc_te, pred["det_pred"], pred["cat_pred"],
                      pred["rc_pred"], cascaded=True)
    auroc = (float(roc_auc_score(y_det_te, pred["det_prob"]))
             if len(np.unique(y_det_te)) > 1 else 0.0)
    diag = prototype_diagnostics(model, pred, y_det_te, data)

    faulty = y_det_te == 1
    plot_data = {
        "embeddings": pred["z"].cpu().numpy(),
        "y_detect_true": y_det_te,
        "y_detect_pred": pred["det_pred"],
        "y_detect_score": pred["det_prob"],
        "y_category_true": y_cat_te,
        "y_category_pred": pred["cat_pred"],
        "faulty_mask": faulty,
        "group_names": model.group_names,
        "level3_ce_proto_agreement": diag["ce_proto_agreement"],
        "level3_proto_margin": diag["mean_margin"],
        "rc_embeddings": {}, "rc_labels": {}, "explanations": {},
    }
    plot_data.update(collect_proto_eval_artifacts(model, pred, y_det_te, y_cat_te, y_rc_te, data))
    with torch.no_grad():
        for ci, cat in enumerate(names):
            rows = np.flatnonzero(faulty & (pred["cat_pred"] == ci))
            if len(rows) == 0 or cat not in model._prototypes:
                continue
            expls = model.explain_diagnosis(pred["h"][rows], cat)
            plot_data["explanations"][cat] = expls
            # Labels are the predicted root causes r_hat that the explanations describe.
            plot_data["rc_labels"][cat] = pred["rc_local"][rows]
            plot_data["rc_embeddings"][cat] = pred["z"][rows].cpu().numpy()

    r4 = lambda v: round(float(v), 4)  # noqa: E731
    per_cat = s["L2_per_category"]
    return {
        "detection_auroc": r4(auroc),
        "detection_f1": r4(s["L1_f1"]),
        "detection_precision": r4(s["L1_precision"]),
        "detection_recall": r4(s["L1_recall"]),
        "category_f1": r4(s["L2_f1"]),
        "category_precision": r4(s["L2_precision"]),
        "category_recall": r4(s["L2_recall"]),
        "per_category_f1": {k: r4(v["f1"]) for k, v in per_cat.items()},
        "per_category_precision": {k: r4(v["precision"]) for k, v in per_cat.items()},
        "per_category_recall": {k: r4(v["recall"]) for k, v in per_cat.items()},
        "rc_f1_predicted_macro": r4(s["L3_f1"]),
        "rc_prec_predicted_macro": r4(s["L3_precision"]),
        "rc_rec_predicted_macro": r4(s["L3_recall"]),
        "rc_f1_predicted_category": {k: r4(v) for k, v in s["L3_per_family"].items()},
        "rc_acc_given_correct_category": r4(s["L3_acc_given_correct_category"]),
        "per_rootcause_predicted_route_metrics": {
            k: {mk: (r4(mv) if isinstance(mv, float) else mv) for mk, mv in v.items()}
            for k, v in s["L3_per_rootcause"].items()},
        "category_f1_cascaded": r4(sc["L2_f1"]),
        "rc_f1_cascaded": r4(sc["L3_f1"]),
        "rc_ce_proto_agreement": r4(diag["ce_proto_agreement"]),
        "rc_proto_margin": r4(diag["mean_margin"]),
        "plot_data": plot_data,
    }


# ---------------------------------------------------------------------------
# Nested cross-validation
# ---------------------------------------------------------------------------

def run_experiment(arch, use_graph=True, use_sep=True, config=None):
    """Nested grouped cross-validation of one ablation variant.

    Args:
        arch:      "encoder" or "decoder".
        use_graph: False removes FPG message passing (-FPG, -FPG-Sep).
        use_sep:   False removes the separation loss (-Sep, -FPG-Sep).
        config:    training config (see load_config) and experiment hooks.
    """
    config = {**load_config(), **(config or {})}
    variant = variant_name(use_graph, use_sep)
    grid = hyperparameter_grid(config, use_graph)
    seed = int(config.get("seed", 42))

    print(f"\n{'=' * 70}")
    print(f"DEFault++ {arch.upper()} | variant {variant} | grid points {len(grid)}")
    print(f"{'=' * 70}")

    data = config.get("data") or load_data(arch)
    X, groups = data["X"], data["groups"]
    y_detect, y_category, y_rootcause = data["y_detect"], data["y_category"], data["y_rootcause"]

    n_inner = int(config.get("n_inner_folds", 5))
    if config.get("outer_splits") is not None:
        outer_splits = list(config["outer_splits"](data))
    else:
        outer_splits = list(GroupKFold(n_splits=int(config.get("n_outer_folds", 5)))
                            .split(X, y_detect, groups))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _fit(cfg, X_a, ya, X_b, yb, g_idx, fit_seed):
        set_seed(fit_seed)
        g_dims = {g: len(i) for g, i in g_idx.items()}
        model = build_model(arch, g_dims, sorted(g_dims), data["n_categories"],
                            data["category_sizes"], cfg, use_graph=use_graph,
                            X_train=X_a, group_indices=g_idx).to(device)
        scaler, curves = train_one_fold(model, X_a, *ya, X_b, *yb, g_idx, data, cfg,
                                        use_sep=use_sep)
        return model, scaler, curves

    fold_results = []
    for fold_idx, (tr_idx, te_idx) in enumerate(outer_splits):
        t0 = time.time()
        tr_idx, te_idx = np.asarray(tr_idx), np.asarray(te_idx)
        y_tr = (y_detect[tr_idx], y_category[tr_idx], y_rootcause[tr_idx])
        strat = np.where(y_tr[0] == 1, y_tr[1] + 1, 0)
        inner_splits = list(StratifiedGroupKFold(n_splits=n_inner).split(
            np.zeros(len(tr_idx)), strat, groups[tr_idx]))
        fold_seed = seed + fold_idx

        # Inner loop: grid search with feature processing fit per inner fold.
        inner_scores = {}
        selected = grid[0]
        if len(grid) > 1:
            processed = []
            for in_tr, in_val in inner_splits:
                a, b = tr_idx[in_tr], tr_idx[in_val]
                X_a, X_b, _, g_idx, _ = apply_processing_in_fold(
                    X[a], X[b], data["feature_names"], y_detect[a], arch)
                processed.append((X_a, X_b, g_idx, a, b))
            best_mean = -np.inf
            for point in grid:
                cfg = {**config, **point}
                scores = []
                for X_a, X_b, g_idx, a, b in processed:
                    _, _, curves = _fit(
                        cfg, X_a, (y_detect[a], y_category[a], y_rootcause[a]),
                        X_b, (y_detect[b], y_category[b], y_rootcause[b]), g_idx, fold_seed)
                    scores.append(curves["best_val_metric"])
                mean = float(np.mean(scores))
                inner_scores[json.dumps(point, sort_keys=True)] = round(mean, 4)
                print(f"    inner {point}: mean score {mean:.4f}")
                if mean > best_mean:
                    best_mean, selected = mean, point

        # Refit on the outer training rows with the selected configuration.
        cfg = {**config, **selected}
        X_tr, X_te, feat_names_proc, g_idx, _ = apply_processing_in_fold(
            X[tr_idx], X[te_idx], data["feature_names"], y_tr[0], arch)
        fit_rows, val_rows = inner_splits[0]
        model, scaler, curves = _fit(
            cfg, X_tr[fit_rows], tuple(y[fit_rows] for y in y_tr),
            X_tr[val_rows], tuple(y[val_rows] for y in y_tr), g_idx, fold_seed)

        fold_res = evaluate_one_fold(
            model, scaler, X_te, y_detect[te_idx], y_category[te_idx],
            y_rootcause[te_idx], g_idx, data)
        fold_res["training_curves"] = curves
        fold_res["test_index"] = te_idx
        fold_res["selected_config"] = {
            "n_message_passing": int(cfg.get("n_message_passing", 3)) if use_graph else 0,
            **{k: v for k, v in selected.items() if k != "n_message_passing"},
            "best_epoch": curves["best_epoch"],
            "inner_scores": inner_scores,
        }
        if config.get("fold_callback") is not None:
            fold_res["callback"] = config["fold_callback"](fold=dict(
                fold_idx=fold_idx, model=model, scaler=scaler,
                X_tr=X_tr, X_te=X_te, feature_names=feat_names_proc,
                group_indices=g_idx, train_index=tr_idx,
                test_index=te_idx, data=data))
        fold_results.append(fold_res)
        print(f"  Fold {fold_idx + 1}/{len(outer_splits)}: "
              f"L1={fold_res['detection_f1']:.4f}  "
              f"L2={fold_res['category_f1']:.4f}  "
              f"L3={fold_res['rc_f1_predicted_macro']:.4f}  "
              f"rounds={fold_res['selected_config']['n_message_passing']}  "
              f"[{time.time() - t0:.1f}s]")

    def agg(key):
        vals = [r[key] for r in fold_results]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    def agg_dict(key, names):
        return {n: round(float(np.mean([r[key].get(n, 0.0) for r in fold_results])), 4)
                for n in names}

    cats = data["category_names"]
    rc_keys = sorted({k for r in fold_results for k in r["per_rootcause_predicted_route_metrics"]})
    per_rc = {}
    for key in rc_keys:
        entries = [r["per_rootcause_predicted_route_metrics"].get(key) for r in fold_results]
        present = [e for e in entries if e]
        per_rc[key] = {"family": present[0]["family"], "root_cause": present[0]["root_cause"],
                       **{m: round(float(np.mean([e[m] for e in present])), 4)
                          for m in ("f1", "precision", "recall")}}

    summary = {
        "arch": arch,
        "variant": variant,
        "use_graph": use_graph,
        "use_sep": use_sep,
        "n_folds": len(fold_results),
        "fold_metrics": [
            {"detection_f1": r["detection_f1"], "category_f1": r["category_f1"],
             "rc_f1_predicted_macro": r["rc_f1_predicted_macro"]}
            for r in fold_results],
        "fold_selected_config": [r["selected_config"] for r in fold_results],
        "fold_test_index": [r["test_index"] for r in fold_results],
        "fold_callback_results": [r.get("callback") for r in fold_results],
        # Level 1
        "stage1_detection_auroc": agg("detection_auroc"),
        "stage1_detection_f1": agg("detection_f1"),
        "stage1_detection_precision": agg("detection_precision"),
        "stage1_detection_recall": agg("detection_recall"),
        # Level 2
        "stage2_category_f1": agg("category_f1"),
        "stage2_category_precision": agg("category_precision"),
        "stage2_category_recall": agg("category_recall"),
        "stage2_per_category_f1": agg_dict("per_category_f1", cats),
        "stage2_per_category_precision": agg_dict("per_category_precision", cats),
        "stage2_per_category_recall": agg_dict("per_category_recall", cats),
        "stage2_category_f1_cascaded": agg("category_f1_cascaded"),
        # Level 3
        "stage3_rc_pred_cat_macro": agg("rc_f1_predicted_macro"),
        "stage3_rc_pred_cat_precision": agg("rc_prec_predicted_macro"),
        "stage3_rc_pred_cat_recall": agg("rc_rec_predicted_macro"),
        "stage3_rc_pred_cat_by_family": agg_dict("rc_f1_predicted_category", cats),
        "stage3_per_rootcause_predicted_route": per_rc,
        "stage3_rc_acc_given_correct_category": agg("rc_acc_given_correct_category"),
        "stage3_rc_f1_cascaded": agg("rc_f1_cascaded"),
        "fold_plot_data": [r["plot_data"] for r in fold_results],
        "fold_training_curves": [r["training_curves"] for r in fold_results],
        "config": {k: v for k, v in config.items() if not callable(v) and k != "data"},
        "timestamp": datetime.now().isoformat(),
    }

    print(f"\n  SUMMARY {arch.upper()} [{variant}]:")
    for label, key in (("Level 1 AUROC", "stage1_detection_auroc"),
                       ("Level 1 F1   ", "stage1_detection_f1"),
                       ("Level 2 F1   ", "stage2_category_f1"),
                       ("Level 3 F1   ", "stage3_rc_pred_cat_macro")):
        print(f"    {label} = {summary[key]['mean']:.4f} +/- {summary[key]['std']:.4f}")
    print(f"    Selected rounds per fold: "
          f"{[c['n_message_passing'] for c in summary['fold_selected_config']]}")
    return summary


JSON_SKIP_KEYS = {"plot_data", "training_curves", "fold_plot_data", "fold_training_curves",
                  "fold_test_index", "fold_callback_results"}


def main():
    ap = argparse.ArgumentParser(description="DEFault++ nested cross-validation")
    ap.add_argument("--arch", choices=["encoder", "decoder", "both"], default="both")
    ap.add_argument("--no-fpg", action="store_true",
                    help="Remove FPG message passing (-FPG variant)")
    ap.add_argument("--no-sep", action="store_true",
                    help="Remove the separation loss, beta = gamma = 0 (-Sep variant)")
    ap.add_argument("--no-tune", action="store_true",
                    help="Skip the inner grid search and use the default values")
    ap.add_argument("--output", default=None, help="Output directory")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--n-inner-folds", type=int, default=None)
    args = ap.parse_args()

    config = load_config()
    for key, val in (("epochs", args.epochs), ("patience", args.patience),
                     ("n_inner_folds", args.n_inner_folds)):
        if val is not None:
            config[key] = val
    if args.no_tune:
        config["tune_hyperparameters"] = False

    use_graph, use_sep = not args.no_fpg, not args.no_sep
    slug = VARIANT_FILE_SLUGS[variant_name(use_graph, use_sep)]
    output_dir = Path(args.output) if args.output else RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    for arch in (["encoder", "decoder"] if args.arch == "both" else [args.arch]):
        summary = run_experiment(arch, use_graph=use_graph, use_sep=use_sep, config=config)
        out_file = output_dir / f"{arch}_{slug}.json"
        out_file.write_text(json.dumps(
            {k: v for k, v in summary.items() if k not in JSON_SKIP_KEYS}, indent=2))
        print(f"  Saved -> {out_file}")


if __name__ == "__main__":
    main()
