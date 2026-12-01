"""Repeated grouped CV and paired fold comparisons.

Repeated CV. The full model is trained under ten repetitions of 5-fold grouped
CV, each repetition with a different random assignment of model-task
pairs to folds. Each repetition gives one score per level, the mean of
its five per-fold scores. The output reports the
mean and SD (ddof = 1) of the ten repetition scores, so the SD is taken
over ten complete five-fold runs and the 50 folds are never treated as
50 independent runs. Rows: Level 1, Level 2 and Level 3 level-wise, and
Level 2 and Level 3 cascaded (``common.score_levels``).

Paired comparisons. Every variant is trained on exactly the same 50 outer folds (ten
repetitions times five folds), which are the paired unit. For each
comparison the script takes the 50 per-fold differences (full minus
variant) and applies the corrected repeated k-fold CV t test of Nadeau
and Bengio (2003), in the form of Bouckaert and Frank (2004), which
inflates the variance of the mean difference by 1/50 + n_test/n_train to
account for the training rows that folds share. The output gives the mean
difference, its corrected 95% t interval, the p-value, and the Holm
adjustment within one family per architecture:
  ablation      full versus -FPG, -Sep, rewired, random and flat GBDT, at
                Levels 1, 2 and 3 (level-wise)
  edge_weights  binary FPG versus sensitivity-weighted and learned (GAT) edge
                          weights, at Levels 1, 2 and 3 (level-wise)
Flat GBDT uses the processing and inner model selection of
``baselines.py`` on the same folds.

Usage:
    python experiments/repeated_cv.py --arch encoder --repeats 10
    python experiments/repeated_cv.py --arch decoder --variants full sensitivity learned
"""
from __future__ import annotations

import argparse

import numpy as np

from baselines import flat_levels
from common import (apply_processing_in_fold, collect_predictions, corrected_repeated_cv_ttest,
                    holm, load_data, quick, repeated_group_splits, run_defaultpp, save,
                    score_levels, stack_predictions)
from fpg_variants import variant_hooks

LEVELS = ("L1", "L2", "L3")
FAMILIES = {
    "ablation": ["-FPG", "-Sep", "rewired", "random", "flat_gbdt"],
    "edge_weights": ["sensitivity", "learned"],
}
ALL_VARIANTS = ["full"] + FAMILIES["ablation"] + FAMILIES["edge_weights"]


def defaultpp_folds(arch, data, split_fn, **kwargs) -> list[dict]:
    """Per-fold level-wise and cascaded scores of one DEFault++ variant."""
    s = run_defaultpp(arch, data=data, outer_splits=split_fn,
                      fold_callback=collect_predictions, **kwargs)
    pred = stack_predictions(s)
    out = []
    for _, p in pred.groupby("fold", sort=True):
        args = (data, p["row"].to_numpy(), p["det_pred"], p["cat_pred"], p["rc_pred"])
        lw, cas = score_levels(*args), score_levels(*args, cascaded=True)
        out.append({"L1": lw["L1_f1"], "L2": lw["L2_f1"], "L3": lw["L3_f1"],
                    "L2_cascaded": cas["L2_f1"], "L3_cascaded": cas["L3_f1"]})
    return out


def gbdt_folds(arch, data, splits) -> list[dict]:
    out = []
    n_inner = 2 if quick() else 5
    for tr, te in splits:
        Xp_tr, Xp_te, *_ = apply_processing_in_fold(data["X"][tr], data["X"][te],
                                                    data["feature_names"],
                                                    data["y_detect"][tr], arch)
        s = score_levels(data, te, *flat_levels("gbdt", data, tr, te, Xp_tr, Xp_te, n_inner))
        out.append({"L1": s["L1_f1"], "L2": s["L2_f1"], "L3": s["L3_f1"]})
    return out


def per_repeat(folds, key, k=5):
    return np.array([f[key] for f in folds], dtype=float).reshape(-1, k).mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["encoder", "decoder"], required=True)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--variants", nargs="+", default=ALL_VARIANTS, choices=ALL_VARIANTS)
    args = ap.parse_args()

    data = load_data(args.arch)
    split_fn = repeated_group_splits(args.repeats)
    splits = split_fn(data)
    test_frac = float(np.mean([len(te) / len(data["y_detect"]) for _, te in splits]))
    hooks = variant_hooks(0)
    variants = ["full"] + [v for v in args.variants if v != "full"]

    runs = {}
    for v in variants:
        if v == "flat_gbdt":
            runs[v] = gbdt_folds(args.arch, data, splits)
        elif v == "-FPG":
            runs[v] = defaultpp_folds(args.arch, data, split_fn, use_graph=False)
        elif v == "-Sep":
            runs[v] = defaultpp_folds(args.arch, data, split_fn, use_sep=False)
        elif v == "full":
            runs[v] = defaultpp_folds(args.arch, data, split_fn)
        else:
            runs[v] = defaultpp_folds(args.arch, data, split_fn, **hooks[v])

    keys = ("L1", "L2", "L3", "L2_cascaded", "L3_cascaded")
    full_model = {}
    for key in keys:
        reps = per_repeat(runs["full"], key)
        full_model[key] = {"mean": float(reps.mean()),
                           "sd_over_repeats": float(reps.std(ddof=1)) if len(reps) > 1 else None,
                           "repeat_scores": reps.tolist()}

    paired = {}
    for family, members in FAMILIES.items():
        rows = []
        for v in members:
            if v not in runs:
                continue
            for lvl in LEVELS:
                diff = (np.array([f[lvl] for f in runs["full"]])
                        - np.array([f[lvl] for f in runs[v]]))
                t = corrected_repeated_cv_ttest(diff, test_frac)
                rows.append({"comparison": f"{'binary' if family == 'edge_weights' else 'full'} vs {v}",
                             "level": lvl, "diff": t["mean"], "ci95": t["ci95"],
                             "t": t["t"], "df": t["df"], "p": t["p"],
                             "n_paired_folds": len(diff)})
        for r, p_adj in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = float(p_adj)
        paired[family] = rows

    save({"repeats": args.repeats, "paired_unit": "outer fold (repeat x fold)",
          "test": "corrected repeated k-fold CV t test (Nadeau and Bengio 2003)",
          "mean_test_fraction": test_frac, "full_model": full_model, "paired": paired,
          "per_fold": runs}, f"repeated_cv_{args.arch}.json")


if __name__ == "__main__":
    main()
