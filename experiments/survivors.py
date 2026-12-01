"""Detection of surviving mutants.

A surviving mutant passed structural verification (the fault is in the
model) and completed all five seed pairs, but the sign-flip test did not
flag a change in the task metric, so the benchmark leaves it out. The
benchmark CLI writes each survivor to the discard log
``<stem>.discarded.jsonl`` next to the dataset CSV, as a record with
``status == "survived"``. That record holds the survivor's ``model``,
``task``, ``operator_id``, its injected labels ``fault_category`` and
``fault_subcategory``, and its ``features``. The features are the
faulty-run features averaged over seeds, keyed by the dataset's feature
column names. This script reads those records.

Survivors are never used for training. For each outer fold of the
standard 5-fold grouped CV, the models trained on the benchmark rows of
the training model-task pairs score the survivors of the held-out pairs,
so every survivor is scored once by a model that never saw its pair.
Survivors of pairs outside the benchmark are counted and left unscored.

DEFault++: Level 1 recall (share of survivors flagged as faulty) and,
among the flagged survivors only, Level 2 accuracy and Level 3 accuracy
(category and root cause both correct), using the injected labels.

Baselines with a detection output (the baselines of ``baselines.py``), trained on
the same fold's training rows exactly as in ``baselines.py``: Level 1
recall on the same survivors.

Usage:
    python experiments/survivors.py --arch encoder
    python experiments/survivors.py --arch encoder --discard-log data/encoder_dataset.discarded.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import baselines as B
from common import apply_processing_in_fold, load_data, predict_fold, quick, run_defaultpp, save


def default_discard_log(arch: str) -> Path:
    """Discard log that the benchmark CLI writes next to ``{arch}_dataset.csv``."""
    from repo_paths import DATA_ROOT
    return DATA_ROOT / f"{arch}_dataset.discarded.jsonl"


def read_survivors(path: str | Path, data: dict
                   ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Survivor records of a discard log, with their groups and label indices.

    Returns the survivors as a table (metadata columns plus one column per
    feature), their model-task group keys in the format of
    ``load_data()["groups"]``, and their category and root-cause indices
    (-1 when the label is not in the benchmark's label space).
    """
    records = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("status") == "survived":
                records.append(rec)
    meta = pd.DataFrame([{k: r.get(k) for k in ("config_id", "model", "task", "operator_id",
                                                 "fault_category", "fault_subcategory")}
                         for r in records])
    feats = pd.DataFrame([r.get("features") or {} for r in records], dtype=float)
    surv = pd.concat([meta, feats], axis=1) if records else meta
    if not records:
        return surv, np.array([], dtype=str), np.array([], int), np.array([], int)
    groups = np.array([f"{m}__{t}" for m, t in zip(surv["model"], surv["task"])])
    cat, rc = surv["fault_category"], surv["fault_subcategory"]
    cat_idx = {c: i for i, c in enumerate(data["category_names"])}
    # Root causes are indexed by (category, root cause) pairs.
    rc_idx = {(c, name): gi for c, members in data["category_to_rootcauses"].items()
              for gi, name in members}
    s_cat = cat.map(cat_idx).fillna(-1).astype(int).to_numpy()
    s_rc = np.array([rc_idx.get((c, r), -1) for c, r in zip(cat, rc)], dtype=int)
    return surv, groups, s_cat, s_rc


def baseline_detections(data, arch, tr, Xs) -> dict:
    """Detection output of every baseline for the survivor rows Xs."""
    X, names, y = data["X"], data["feature_names"], data["y_detect"]
    dnn = B.group_mask(names, B.MODEL_LEVEL_GROUPS)
    dnn_names = [n for n, k in zip(names, dnn) if k]
    out = {"autotrainer": B.autotrainer(Xs[:, dnn], dnn_names),
           "deepdiagnosis": B.deepdiagnosis(Xs[:, dnn], dnn_names),
           "default_rf": B.fit_predict("rf", X[tr][:, dnn], y[tr], Xs[:, dnn]),
           "deepfd": B.fit_predict("vote", X[tr][:, dnn], y[tr], Xs[:, dnn]),
           "attnchecker": B.attnchecker(X[tr], y[tr], Xs, names),
           "atpatch": B.atpatch(X[tr], y[tr], Xs, names)}
    Xp_tr, Xp_s, *_ = apply_processing_in_fold(X[tr], Xs, names, y[tr], arch)
    n_inner = 2 if quick() else 5
    out["default_rf_full"] = B.fit_predict("rf", Xp_tr, y[tr], Xp_s)
    out["deepfd_full"] = B.fit_predict("vote", Xp_tr, y[tr], Xp_s)
    for kind in ("gbdt", "mlp"):
        out[f"flat_{kind}"] = B.fit_predict(kind, Xp_tr, y[tr], Xp_s, data["groups"][tr], n_inner)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["encoder", "decoder"], required=True)
    ap.add_argument("--discard-log", default=None,
                    help="Discard log of the benchmark CLI. Default: "
                         "DEFAULTPP_DATA/{arch}_dataset.discarded.jsonl")
    args = ap.parse_args()

    data = load_data(args.arch)
    log_path = args.discard_log or default_discard_log(args.arch)
    surv, s_groups, s_cat, s_rc = read_survivors(log_path, data)
    Xs_all = surv.reindex(columns=data["feature_names"]).to_numpy(np.float32)

    def score_survivors(fold):
        test_pairs = set(data["groups"][fold["test_index"]])
        rows = np.where(np.isin(s_groups, list(test_pairs)))[0]
        if len(rows) == 0:
            return {"rows": rows}
        tr = fold["train_index"]
        _, X_s, *_ = apply_processing_in_fold(data["X"][tr], Xs_all[rows], data["feature_names"],
                                              data["y_detect"][tr], args.arch)
        p = predict_fold(fold, X_te=X_s)
        return {"rows": rows, "det": p["det_pred"], "cat": p["cat_pred"], "rc": p["rc_pred"],
                "baselines": baseline_detections(data, args.arch, tr, Xs_all[rows])}

    summary = run_defaultpp(args.arch, data=data, fold_callback=score_survivors)
    parts = [r for r in summary["fold_callback_results"] if len(r["rows"])]
    rows = np.concatenate([r["rows"] for r in parts]) if parts else np.array([], int)
    det = np.concatenate([r["det"] for r in parts]) if parts else np.array([], int)
    cat = np.concatenate([r["cat"] for r in parts]) if parts else np.array([], int)
    rc = np.concatenate([r["rc"] for r in parts]) if parts else np.array([], int)
    flagged = det == 1
    cat_ok = cat[flagged] == s_cat[rows][flagged]
    rc_ok = cat_ok & (rc[flagged] == s_rc[rows][flagged])
    base = {}
    if parts:
        for name in parts[0]["baselines"]:
            hits = np.concatenate([r["baselines"][name] for r in parts])
            base[name] = {"detected": int(hits.sum()), "L1_recall": float(hits.mean())}
    save({"survivors_in_file": int(len(surv)), "survivors_scored": int(len(rows)),
          "unscored_pairs_outside_benchmark": int(len(surv) - len(rows)),
          "defaultpp": {
              "detected": int(flagged.sum()), "missed": int((~flagged).sum()),
              "L1_recall": float(flagged.mean()) if len(rows) else None,
              "L2_acc_among_detected": float(cat_ok.mean()) if flagged.any() else None,
              "L3_acc_among_detected": float(rc_ok.mean()) if flagged.any() else None},
          "baselines_L1_recall": base},
         f"survivors_{args.arch}.json")


if __name__ == "__main__":
    main()
