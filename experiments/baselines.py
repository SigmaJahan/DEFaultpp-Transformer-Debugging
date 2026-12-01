"""Comparison of DEFault++ with baseline fault detectors and diagnosers.

All baselines use the same outer folds as DEFault++ (5-fold GroupKFold
over the model-task pairs of ``load_data``). Every score is computed per
outer fold with ``common.score_levels`` and then
averaged over the five folds, as for DEFault++.

Level 1 baselines on their own feature subsets:
  autotrainer      AutoTrainer's published symptom rules and thresholds
  deepdiagnosis    DeepDiagnosis' published symptom rules
  default_rf       DEFault: random forest on its DNN-level features
  deepfd           DeepFD: KNN + decision tree + random forest, majority vote
DEFault and DeepFD monitor model-level training traces, so their own
features are the Training dynamics and Validation performance groups of
the DEFault++ feature set. Their learners keep the settings of the original tools, and
their inputs are standardized on the training rows of each fold.

Same features as DEFault++ (this separates the effect of the features from
the effect of the method):
  default_rf_full, deepfd_full, flat_gbdt, flat_mlp
These four see every DEFault++ feature after the DEFault++ feature
processing (``apply_processing_in_fold``), fit on the training rows of
each fold. flat_gbdt and flat_mlp select their hyperparameters with an
inner StratifiedGroupKFold over the training model-task pairs (the
same inner protocol as DEFault++) and also predict Level 2 and Level 3
directly, with one flat classifier per level and no feature groups or
FPG. Their Level 3 prediction counts as correct only with the correct
category, as for DEFault++.

Transformer-specific tools adapted to runtime features:
  attnchecker      flags a run when an Attention or Score measurement is
                   NaN or Inf, using the columns that are always finite in
                   the clean training runs
  atpatch          flags a run whose Attention or Score statistics fall
                   outside the 1st-99th percentile band of the clean
                   training runs

The script scores DEFault-bench. Scoring the eleven real-world faults needs
feature vectors of the eleven real-world faults, which this repository
does not contain, so it is not computed here.

Usage:
    python experiments/baselines.py --arch encoder
"""
from __future__ import annotations

import argparse
import itertools
import re

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import (apply_processing_in_fold, assign_feature_to_group, load_data, quick, save,
                    score_levels)

MODEL_LEVEL_GROUPS = ("training_dynamics", "validation_perf")
ATTENTION_GROUPS = ("attention", "score")


def group_mask(names, groups):
    return np.array([assign_feature_to_group(n) in groups for n in names])


def _col(names, *patterns):
    for p in patterns:
        for i, n in enumerate(names):
            if re.search(p, n):
                return i
    return None


def autotrainer(X, names):
    """VG / EG / DR / OL / SC rules (AutoTrainer, ICSE'21)."""
    g = _col(names, r"grad_abs_max.*final", r"grad_norm.*final")
    z = _col(names, r"grad_zero")
    ls = _col(names, r"^loss.*slope", r"loss.*slope")
    acs = _col(names, r"accuracy.*slope", r"primary_metric.*slope")
    ac = _col(names, r"accuracy.*final_value", r"primary_metric.*final")
    pred = np.zeros(len(X), dtype=int)
    for i, x in enumerate(X):
        hit = False
        if g is not None:
            hit |= (np.isnan(x[g]) or x[g] < 1e-4 or x[g] > 70)
        if z is not None and not np.isnan(x[z]):
            hit |= x[z] > 0.7
        if ls is not None and not np.isnan(x[ls]):
            hit |= abs(x[ls]) > 0.5
        if acs is not None and ac is not None and not np.isnan(x[acs]):
            hit |= abs(x[acs]) < 0.01 and x[ac] < 0.6
        pred[i] = int(hit)
    return pred


def deepdiagnosis(X, names):
    """Numerical error / unchanged weight / dead node / loss not decreasing /
    accuracy not increasing / vanishing gradient (DeepDiagnosis, ICSE'22)."""
    g = _col(names, r"grad_abs_max.*final", r"grad_norm.*final")
    z = _col(names, r"grad_zero")
    ls = _col(names, r"^loss.*slope", r"loss.*slope")
    acs = _col(names, r"accuracy.*slope", r"primary_metric.*slope")
    up = _col(names, r"update_ratio.*final")
    pred = np.zeros(len(X), dtype=int)
    for i, x in enumerate(X):
        hit = bool(np.isnan(x).any())
        if up is not None and not np.isnan(x[up]):
            hit |= abs(x[up]) < 1e-6
        if z is not None and not np.isnan(x[z]):
            hit |= x[z] > 0.7
        if ls is not None and not np.isnan(x[ls]):
            hit |= x[ls] >= 0
        if acs is not None and not np.isnan(x[acs]):
            hit |= x[acs] <= 0
        if g is not None and not np.isnan(x[g]):
            hit |= x[g] < 1e-7
        pred[i] = int(hit)
    return pred


def attnchecker(X_tr, y_tr, X_te, names):
    att = group_mask(names, ATTENTION_GROUPS)
    measured = att & np.isfinite(X_tr[y_tr == 0]).all(axis=0)
    return (~np.isfinite(X_te[:, measured])).any(axis=1).astype(int)


def atpatch(X_tr, y_tr, X_te, names):
    cols = np.flatnonzero(group_mask(names, ATTENTION_GROUPS))
    clean = X_tr[y_tr == 0][:, cols]
    lo, hi = np.nanpercentile(clean, 1, axis=0), np.nanpercentile(clean, 99, axis=0)
    x = X_te[:, cols]
    return (((x < lo) | (x > hi)) & np.isfinite(x)).any(axis=1).astype(int)


class MajorityVote:
    """DeepFD's KNN + DT + RF ensemble with majority voting."""

    def __init__(self):
        self.models = [KNeighborsClassifier(5), DecisionTreeClassifier(max_depth=20, random_state=42),
                       RandomForestClassifier(200, max_depth=20, random_state=42, n_jobs=-1)]

    def fit(self, X, y):
        for m in self.models:
            m.fit(X, y)
        return self

    def predict(self, X):
        votes = np.stack([m.predict(X) for m in self.models])
        return np.array([np.bincount(v).argmax() for v in votes.T])


def _rf(**kw):
    return RandomForestClassifier(200, max_depth=20, class_weight="balanced",
                                  random_state=42, n_jobs=-1, **kw)


# Hyperparameter grids searched on the inner folds. The published
# baselines (rf, vote) keep their original settings.
GRIDS = {
    "rf": [{}],
    "vote": [{}],
    "gbdt": [{"learning_rate": lr, "max_leaf_nodes": leaves}
             for lr, leaves in itertools.product((0.05, 0.1), (15, 31))],
    "mlp": [{"hidden_layer_sizes": hs, "alpha": a}
            for hs, a in itertools.product(((256, 128), (128,)), (1e-4, 1e-3))],
}


def make_learner(kind, params):
    if kind == "rf":
        return _rf()
    if kind == "vote":
        return MajorityVote()
    if kind == "gbdt":
        return HistGradientBoostingClassifier(class_weight="balanced", random_state=42, **params)
    if kind == "mlp":
        return MLPClassifier(early_stopping=True, max_iter=300, random_state=42, **params)
    raise KeyError(kind)


def _scaled_fit_predict(kind, params, X_tr, y_tr, X_te):
    sc = StandardScaler().fit(X_tr)
    tr = np.nan_to_num(sc.transform(X_tr))
    te = np.nan_to_num(sc.transform(X_te))
    return make_learner(kind, params).fit(tr, y_tr).predict(te)


def _macro_or_binary(y, p):
    avg = "binary" if set(np.unique(y)) <= {0, 1} else "macro"
    return f1_score(y, p, average=avg, zero_division=0)


def select_params(kind, X_tr, y_tr, groups_tr, n_inner):
    """Inner grouped model selection for one learner."""
    grid = GRIDS[kind][:1] if quick() else GRIDS[kind]
    if len(grid) == 1:
        return grid[0]
    cv = StratifiedGroupKFold(n_splits=n_inner)
    best, best_score = grid[0], -1.0
    for params in grid:
        scores = []
        for itr, iva in cv.split(X_tr, y_tr, groups_tr):
            if len(np.unique(y_tr[itr])) < 2:
                continue
            p = _scaled_fit_predict(kind, params, X_tr[itr], y_tr[itr], X_tr[iva])
            scores.append(_macro_or_binary(y_tr[iva], p))
        if scores and np.mean(scores) > best_score:
            best, best_score = params, float(np.mean(scores))
    return best


def fit_predict(kind, X_tr, y_tr, X_te, groups_tr=None, n_inner: int = 5):
    """Fit one learner on processed training rows and predict X_te."""
    params = select_params(kind, X_tr, y_tr, groups_tr, n_inner) if groups_tr is not None \
        else GRIDS[kind][0]
    return _scaled_fit_predict(kind, params, X_tr, y_tr, X_te)


def flat_levels(kind, data, tr, te, Xp_tr, Xp_te, n_inner):
    """Level 1/2/3 predictions of one flat learner for the test rows."""
    y_det, y_cat, y_rc, groups = (data["y_detect"], data["y_category"], data["y_rootcause"],
                                  data["groups"])
    det = fit_predict(kind, Xp_tr, y_det[tr], Xp_te, groups[tr], n_inner)
    f = y_det[tr] == 1
    cat = fit_predict(kind, Xp_tr[f], y_cat[tr][f], Xp_te, groups[tr][f], n_inner)
    rc = fit_predict(kind, Xp_tr[f], y_rc[tr][f], Xp_te, groups[tr][f], n_inner)
    return det, cat, rc


def outer_folds(data):
    return list(GroupKFold(5).split(data["X"], data["y_detect"], data["groups"]))


def run(arch):
    d = load_data(arch)
    X, names = d["X"], d["feature_names"]
    y_det = d["y_detect"]
    dnn = group_mask(names, MODEL_LEVEL_GROUPS)
    dnn_names = [n for n, k in zip(names, dnn) if k]
    n_inner = 2 if quick() else 5

    l1 = {k: [] for k in ["autotrainer", "deepdiagnosis", "default_rf", "deepfd",
                          "default_rf_full", "deepfd_full", "attnchecker", "atpatch"]}
    flat = {k: [] for k in ["flat_gbdt", "flat_mlp"]}
    for tr, te in outer_folds(d):
        def l1_f1(p):
            return score_levels(d, te, p, np.full(len(te), -1), np.full(len(te), -1))["L1_f1"]
        l1["autotrainer"].append(l1_f1(autotrainer(X[te][:, dnn], dnn_names)))
        l1["deepdiagnosis"].append(l1_f1(deepdiagnosis(X[te][:, dnn], dnn_names)))
        l1["default_rf"].append(l1_f1(fit_predict("rf", X[tr][:, dnn], y_det[tr], X[te][:, dnn])))
        l1["deepfd"].append(l1_f1(fit_predict("vote", X[tr][:, dnn], y_det[tr], X[te][:, dnn])))
        l1["attnchecker"].append(l1_f1(attnchecker(X[tr], y_det[tr], X[te], names)))
        l1["atpatch"].append(l1_f1(atpatch(X[tr], y_det[tr], X[te], names)))

        Xp_tr, Xp_te, *_ = apply_processing_in_fold(X[tr], X[te], names, y_det[tr], arch)
        l1["default_rf_full"].append(l1_f1(fit_predict("rf", Xp_tr, y_det[tr], Xp_te)))
        l1["deepfd_full"].append(l1_f1(fit_predict("vote", Xp_tr, y_det[tr], Xp_te)))
        for kind in ("gbdt", "mlp"):
            det, cat, rc = flat_levels(kind, d, tr, te, Xp_tr, Xp_te, n_inner)
            flat[f"flat_{kind}"].append(score_levels(d, te, det, cat, rc))

    out = {k: {"L1_mean": float(np.mean(v)), "L1_folds": v} for k, v in l1.items()}
    for k, folds in flat.items():
        out[k] = {}
        for lvl in ("L1", "L2", "L3"):
            vals = [f[f"{lvl}_f1"] for f in folds]
            out[k].update({f"{lvl}_mean": float(np.mean(vals)), f"{lvl}_folds": vals})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["encoder", "decoder"], required=True)
    args = ap.parse_args()
    save(run(args.arch), f"baselines_{args.arch}.json")


if __name__ == "__main__":
    main()
