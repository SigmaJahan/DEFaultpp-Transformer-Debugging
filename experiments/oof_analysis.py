"""Breakdowns of DEFault++'s out-of-fold predictions.

One standard run (5-fold grouped CV) stores the Level 1/2/3 prediction
of every held-out row. All scores use ``common.score_levels`` per outer
fold, averaged over the five folds.

  levels      Level-wise F1 (the default evaluation) and
              cascaded F1, where detection and category mistakes carry
              forward, on the same populations, plus root-cause accuracy
              among truly faulty rows with the correct category (an
              accuracy, not an F1).
  severity    Level 1/2/3 F1 by the low, medium and high severity settings
              (``common.severity_levels``). Each stratum
              holds its faulty rows and all clean rows of the fold, so
              Level 1 F1 compares the stratum's faults with the same clean
              runs. Rows of binary operators (``fixed``) are reported as
              their own stratum.
  reweighted  Level 1 and Level 2 F1 with per-row weights that
              change the mix of fault categories. The model and its
              predictions do not change. Only the scoring weights do.
              Real-weighted: within the seven attention categories, the
              faulty rows of category c get weight
              real_share(c) / bench_share(c), with the real shares of the
              292 attention faults of the real-fault study
              (``real_fault_shares.json``)
              and the bench shares of the
              attention-category rows of this benchmark, so the attention
              faults take the real mix while their total weight stays the
              same. Architecture categories have no real-world share
              and keep weight 1. Clean rows keep weight 1, so the
              faulty-to-clean prevalence is unchanged.
              Silent/latent-weighted: the attention-category weights are
              further multiplied by the share of faults in that category
              with silent or latent symptoms, renormalized so the
              attention faults again keep their total weight. These
              per-category shares are not built in, so they are read from ``--silent`` (a JSON file
              {category: share}). Without that file the silent/latent
              column is not computed.

Usage:
    python experiments/oof_analysis.py --arch encoder
    python experiments/oof_analysis.py --arch decoder --silent silent_shares.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from common import (RESULTS, collect_predictions, fold_level_scores, load_data, load_meta,
                    pooled_level_scores, run_defaultpp, save, severity_levels,
                    stack_predictions)

REAL_FAULT_SHARES = Path(__file__).with_name("real_fault_shares.json")
REAL_SHARES = json.loads(REAL_FAULT_SHARES.read_text())["shares"]


def by_severity(data, meta, pred):
    sev = severity_levels(meta).to_numpy()[pred["row"].to_numpy()]
    out = {}
    for level in ("low", "medium", "high", "fixed"):
        if (sev == level).sum() == 0:
            continue
        p = pred[(sev == level) | (sev == "clean")]
        out[level] = {"n_faulty": int((sev == level).sum()),
                      "fold_mean": fold_level_scores(data, p),
                      "pooled": pooled_level_scores(data, p)}
    return out


def category_weights(cat: np.ndarray, faulty: np.ndarray, target: dict) -> np.ndarray:
    """Per-row weights that give the attention-category faults the
    ``target`` mix while keeping their total weight (see the docstring)."""
    w = np.ones(len(cat))
    att = faulty & np.isin(cat, list(target))
    n_att = att.sum()
    if n_att == 0:
        return w
    present = [c for c in target if ((cat == c) & att).any()]
    total = sum(target[c] for c in present)
    for c in present:
        m = att & (cat == c)
        w[m] = (target[c] / total) / (m.sum() / n_att)
    return w


def reweighted(data, meta, pred, target: dict) -> dict:
    cat_names = np.asarray(meta["fault_category"].to_numpy(), dtype=object)
    l1, l2 = [], []
    for _, p in pred.groupby("fold", sort=True):
        rows = p["row"].to_numpy()
        y = data["y_detect"][rows]
        f = y == 1
        w = category_weights(cat_names[rows], f, target)
        l1.append(f1_score(y, p["det_pred"], sample_weight=w, zero_division=0))
        yc, cp = data["y_category"][rows][f], p["cat_pred"].to_numpy()[f]
        l2.append(f1_score(yc, cp, labels=sorted(set(yc) | set(cp)), average="macro",
                           sample_weight=w[f], zero_division=0))
    return {"L1_f1": float(np.mean(l1)), "L2_f1": float(np.mean(l2)),
            "L1_folds": l1, "L2_folds": l2, "target_shares": target}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["encoder", "decoder"], required=True)
    ap.add_argument("--silent", help="JSON {category: share with silent or latent symptoms}")
    args = ap.parse_args()

    data = load_data(args.arch)
    meta = load_meta(args.arch, data)
    summary = run_defaultpp(args.arch, data=data, fold_callback=collect_predictions)
    pred = stack_predictions(summary)
    RESULTS.mkdir(parents=True, exist_ok=True)
    pred.to_csv(RESULTS / f"oof_predictions_{args.arch}.csv", index=False)

    out = {"levels": {"level_wise": fold_level_scores(data, pred),
                      "cascaded": fold_level_scores(data, pred, cascaded=True)},
           "severity": by_severity(data, meta, pred),
           "reweighted": {"real": reweighted(data, meta, pred, REAL_SHARES)}}
    if args.silent:
        silent = json.load(open(args.silent))
        target = {c: REAL_SHARES[c] * float(silent.get(c, 0.0)) for c in REAL_SHARES}
        out["reweighted"]["silent_latent"] = reweighted(data, meta, pred, target)
    save(out, f"oof_analysis_{args.arch}.json")


if __name__ == "__main__":
    main()
