"""Generalization checks.

  operator   leave-one-operator-out. Each fold holds out every
             faulty run of one DEForm operator, so training never sees
             that operator. Clean runs are split evenly over the folds, so
             each clean run is tested once and each fold trains on the
             remaining clean runs. A fold holds a single operator, so a
             per-fold Level 2 or Level 3 macro F1 would cover one category
             and one root cause. The script therefore pools the held-out
             predictions of all folds in a group and scores them with the
             ``score_levels`` formulas, for each operator group
             (non-cache attention operators, architecture operators, KV
             cache operators) and for all folds together. Per-fold Level 1
             F1 is also reported. For each fold the output records whether
             the held-out operator's root cause appears in training
             through another operator that shares it.
             Operator ids come from the ``operator_id`` column, one fold
             per operator.
  family     drop one feature family (layer-internal, gradient,
             behavioral, validation) or the operator-instrumenting
             measurements, then retrain with the standard folds.
  model      leave-one-model-out. Each fold holds out all tasks
             of one model. Level 1 F1 per held-out model.
  task       leave-one-task-out. Each fold holds out all models
             on one task. Level 1 F1 per held-out task. Task names follow
             the model-task groups of ``load_data``.

Usage:
    python experiments/generalization.py --arch encoder --protocol operator
    python experiments/generalization.py --arch decoder --protocol family
"""
from __future__ import annotations

import argparse

import numpy as np

from common import (collect_predictions, family_mask, fold_level_scores, leave_one_out_splits,
                    load_data, load_meta, operator_group, operator_ids, pair_keys,
                    pooled_level_scores, run_defaultpp, save, score_levels,
                    stack_predictions, subset_features)

FAMILIES = ["layer_internal", "gradient", "behavioral", "validation",
            "operator_instrumenting"]
GROUPS = ["attention", "architecture", "kv_cache"]


def operator_protocol(arch, data, meta):
    faulty = data["y_detect"] == 1
    ops = operator_ids(meta)
    splitter = leave_one_out_splits(ops, applies=faulty)
    held = sorted(set(ops[faulty]))
    summary = run_defaultpp(arch, data=data, outer_splits=splitter,
                            fold_callback=collect_predictions)
    pred = stack_predictions(summary)
    fold_op = np.array(held)[pred["fold"].to_numpy()]
    fold_group = np.array([operator_group(o) for o in fold_op])

    per_fold = []
    for i, (op, (tr, te)) in enumerate(zip(held, splitter(data))):
        p = pred[pred["fold"] == i]
        rc_held = set(data["y_rootcause"][te][faulty[te]])
        rc_train = set(data["y_rootcause"][tr][faulty[tr]])
        per_fold.append({
            "operator": op, "group": operator_group(op),
            "n_faulty_held_out": int(faulty[te].sum()),
            "root_cause_in_training": bool(rc_held <= rc_train),
            "L1_f1": score_levels(data, p["row"].to_numpy(), p["det_pred"], p["cat_pred"],
                                  p["rc_pred"])["L1_f1"]})
    by_group = {}
    for g in GROUPS:
        m = fold_group == g
        if m.any():
            by_group[g] = {"folds": int(len({o for o in held if operator_group(o) == g})),
                           **pooled_level_scores(data, pred[m])}
    return {"held_out_operators": held, "n_folds": len(held),
            "pooled_by_group": by_group,
            "pooled_all_folds": pooled_level_scores(data, pred),
            "per_fold": per_fold}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["encoder", "decoder"], required=True)
    ap.add_argument("--protocol", choices=["operator", "family", "model", "task"], required=True)
    args = ap.parse_args()

    data = load_data(args.arch)

    if args.protocol == "operator":
        results = operator_protocol(args.arch, data, load_meta(args.arch, data))

    elif args.protocol == "family":
        results = {}
        for fam in FAMILIES:
            keep = family_mask(data["feature_names"], args.arch, fam)
            print(f"dropping {fam}: {int((~keep).sum())} of {len(keep)} columns")
            s = run_defaultpp(args.arch, data=subset_features(data, keep),
                              fold_callback=collect_predictions)
            results[fam] = {"n_dropped": int((~keep).sum()),
                            **fold_level_scores(data, stack_predictions(s))}

    else:
        models, tasks = pair_keys(data)
        keys = models if args.protocol == "model" else tasks
        held = sorted(set(keys))
        s = run_defaultpp(args.arch, data=data, outer_splits=leave_one_out_splits(keys),
                          fold_callback=collect_predictions)
        pred = stack_predictions(s)
        results = {"held_out": {k: score_levels(data, p["row"].to_numpy(), p["det_pred"],
                                                p["cat_pred"], p["rc_pred"])["L1_f1"]
                                for k, (_, p) in zip(held, pred.groupby("fold", sort=True))}}

    save(results, f"generalization_{args.protocol}_{args.arch}.json")


if __name__ == "__main__":
    main()
