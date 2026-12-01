"""Faithfulness of the feature-group explanations.

The prototype-distance-gap ablation (top-2 versus random-2 groups) is
produced by ``hierarchical_graph_category_rootcause/evaluate.py``. This
script runs three further tests (hit, perturb, retrain).

Explanation of one prediction: the per-group share of the margin between
the predicted root-cause prototype and the nearest alternative prototype
in the predicted category (``HierarchicalDiagnosisModel.explain_diagnosis``). A truly faulty held-out row receives an explanation when
Level 1 flags it and its predicted category has root-cause prototypes,
which is when the deployed model produces one. "Removing" a group zeroes
its encoder output before FPG message passing, so the removal also
changes what neighboring groups receive.

Rankings compared in every test:
  dpp      the DEFault++ explanation
  shapley  Shapley values of the feature groups for the same margin,
           estimated by permutation sampling (``--n-perm`` orderings),
           where a coalition keeps its groups and zeroes the others
  random   a uniformly random ordering of the groups

  hit      hit@1 and hit@3: is a top-ranked group one of the
           groups that RELEVANT_GROUPS assigns to the component of the injected
           fault's true category? The denominator is
           every truly faulty held-out row (all faulty instances across
           the five folds). Rows without an explanation count as misses.
           RELEVANT_GROUPS has no group for the Kernel and Variant categories,
           so their rows cannot hit. The output also gives the rates over
           the rows whose category has a relevant group, the number of rows
           with an explanation, and the chance rate per row,
           1 - C(G - r, k) / C(G, k) for r relevant groups out of G.
  perturb  Score = prototype margin of the originally predicted
           root cause (distance to the nearest alternative prototype
           minus distance to the predicted prototype). Removal: drop in
           the score after removing the top-k groups. Retention: drop in
           the score when only the top-k groups are kept (smaller is
           better retention). Both for k = 1..5, reported per k and as the
           mean over k, per architecture. Change rate: share of explained
           rows whose predicted root cause (within the predicted category)
           changes after removing the top 3 groups.
  retrain  Per outer fold, rank the groups by their mean
           explanation share over the fold's training rows only, drop the
           features of the top-1, top-3 or top-5 groups (or of 3 random
           groups, ``--n-random`` draws), retrain on the fold's training
           rows, and score Level 3 F1 on the fold's test rows with
           ``score_levels``. Scores are averaged over the five folds.

Usage:
    python experiments/faithfulness.py --arch encoder --test hit perturb
    python experiments/faithfulness.py --arch encoder --test retrain
"""
from __future__ import annotations

import argparse
from math import comb

import numpy as np
import torch

from common import (load_data, quick, run_defaultpp, save, score_levels, collect_predictions,
                    subset_features)
from defaultplusplus.processing.feature_groups import assign_feature_to_group

# Feature group of each fault category's component. Kernel and Variant
# have no group of their own.
RELEVANT_GROUPS = {
    "masking": {"attention"}, "qkv": {"qkv_alignment"}, "score": {"score"},
    "positional": {"positional"}, "kv_cache": {"cache"}, "embedding": {"embedding"},
    "ffn": {"ffn_output"}, "layernorm": {"layernorm"},
    "residual": {"residual_stream"}, "output": {"output"},
}
KS = (1, 2, 3, 4, 5)
METHODS = ("dpp", "shapley", "random")


@torch.no_grad()
def encode_masked(model, x, group_indices, keep):
    """encode() with group embeddings multiplied by ``keep`` (B x G)
    before message passing."""
    enc = model.group_encoder.forward_flat(x, group_indices)
    h = torch.stack([enc.get(g, torch.zeros(len(x), model.hidden_dim, device=x.device))
                     for g in model.group_encoder.group_names], dim=1)
    h = h * keep.unsqueeze(-1)
    if model.aggregator is not None:
        h = model.aggregator(h)
    return model.projection(h.reshape(len(x), -1)), h


@torch.no_grad()
def margin(model, h, cat, rc_local):
    """Distance to the nearest alternative prototype minus distance to the
    prototype of ``rc_local`` (per row), and the prototype prediction."""
    _, dist, _ = model.diagnose_proto(h, cat)
    d = dist.clone()
    idx = torch.arange(len(d))
    own = d[idx, rc_local]
    d[idx, rc_local] = float("inf")
    return (d.min(dim=1).values - own).cpu().numpy(), dist.argmin(1).cpu().numpy()


def shapley_ranking(model, x, cat, rc_local, groups_idx, n_perm, seed=0):
    """Permutation-sampling estimate of group Shapley values for the margin."""
    rng = np.random.default_rng(seed)
    G = model.n_groups
    phi = np.zeros((len(x), G))
    for _ in range(n_perm):
        keep = torch.zeros(len(x), G, device=x.device)
        _, h = encode_masked(model, x, groups_idx, keep)
        prev, _ = margin(model, h, cat, rc_local)
        for g in rng.permutation(G):
            keep[:, g] = 1.0
            _, h = encode_masked(model, x, groups_idx, keep)
            cur, _ = margin(model, h, cat, rc_local)
            phi[:, g] += cur - prev
            prev = cur
    return np.argsort(-phi, axis=1, kind="stable")


def has_prototypes(model, cat):
    return cat in model._prototypes and model._prototypes[cat].shape[0] >= 2


def explain(fold, X, rows=None):
    """Explanations for the truly faulty rows of X that Level 1 flags and
    whose predicted category has prototypes. Returns the model inputs and,
    per explained row, its position, predicted category, local prediction
    and DEFault++ ranking."""
    model, data = fold["model"], fold["data"]
    dev = next(model.parameters()).device
    xs = np.nan_to_num(fold["scaler"].transform(X), nan=0.0).astype(np.float32)
    x = torch.from_numpy(xs).to(dev)
    G = model.n_groups
    model.eval()
    z, h = encode_masked(model, x, fold["group_indices"], torch.ones(len(x), G, device=dev))
    det = model.detect(z).argmax(-1).cpu().numpy()
    cat_pred = model.categorize(z).argmax(-1).cpu().numpy()
    names = model.group_names
    groups = []
    for ci, cat in enumerate(data["category_names"]):
        r = np.where((det == 1) & (cat_pred == ci) & (rows if rows is not None else True))[0]
        if len(r) == 0 or not has_prototypes(model, cat):
            continue
        rc_local = model.diagnose_proto(h[r], cat)[0]
        expl = model.explain_diagnosis(h[r], cat)
        rank = np.array([[names.index(g) for g, _ in sorted(e.items(), key=lambda t: -t[1])]
                         + [j for j in range(G) if names[j] not in e] for e in expl])
        groups.append((cat, r, rc_local, rank, expl))
    return model, x, h, groups


def analyse_fold(fold, n_perm=30, seed=0):
    model, data = fold["model"], fold["data"]
    te = fold["test_index"]
    faulty = data["y_detect"][te] == 1
    true_cat = np.array(data["category_names"], dtype=object)[np.maximum(data["y_category"][te], 0)]
    model, x, h, groups = explain(fold, fold["X_te"], rows=faulty)
    names, G, gi = model.group_names, model.n_groups, fold["group_indices"]
    rng = np.random.default_rng(seed + int(fold["fold_idx"]))
    n_f = int(faulty.sum())
    pos_of = {int(r): i for i, r in enumerate(np.where(faulty)[0])}
    hits = {f"{m}@{k}": np.zeros(n_f, bool) for m in METHODS for k in (1, 3)}
    explained = np.zeros(n_f, bool)
    relevant_n = np.array([len(RELEVANT_GROUPS.get(c, set()) & set(names))
                           for c in true_cat[faulty]])
    pert = {m: {"remove": {k: [] for k in KS}, "keep": {k: [] for k in KS},
                "changed_top3": []} for m in METHODS}
    for cat, r, rc_local, rank_dpp, _ in groups:
        ranks = {"dpp": rank_dpp,
                 "shapley": shapley_ranking(model, x[r], cat, rc_local, gi, n_perm, seed),
                 "random": np.array([rng.permutation(G) for _ in r])}
        pos = np.array([pos_of[int(i)] for i in r])
        explained[pos] = True
        rel = [[names.index(g) for g in RELEVANT_GROUPS.get(c, set()) if g in names]
               for c in true_cat[r]]
        for m, rk in ranks.items():
            for k in (1, 3):
                hits[f"{m}@{k}"][pos] = [bool(set(rk[i, :k]) & set(rel[i])) for i in range(len(r))]
        base, base_pred = margin(model, h[r], cat, rc_local)
        for m, rk in ranks.items():
            for k in KS:
                for mode in ("remove", "keep"):
                    keep = torch.ones(len(r), G, device=x.device) if mode == "remove" \
                        else torch.zeros(len(r), G, device=x.device)
                    for i, top in enumerate(rk[:, :k]):
                        keep[i, top] = 0.0 if mode == "remove" else 1.0
                    _, hm = encode_masked(model, x[r], gi, keep)
                    mg, pred = margin(model, hm, cat, rc_local)
                    pert[m][mode][k] += list(base - mg)
                    if mode == "remove" and k == 3:
                        pert[m]["changed_top3"] += list(pred != base_pred)
    return {"G": G, "hits": hits, "explained": explained, "relevant_n": relevant_n,
            "perturb": pert}


def merge(results):
    G = results[0]["G"]
    explained = np.concatenate([r["explained"] for r in results])
    rel_n = np.concatenate([r["relevant_n"] for r in results])
    has_rel = rel_n > 0
    hit = {}
    for key in results[0]["hits"]:
        v = np.concatenate([r["hits"][key] for r in results])
        hit[key] = {"all_faulty": float(v.mean()),
                    "rows_with_relevant_group": float(v[has_rel].mean()) if has_rel.any() else None}
    for k in (1, 3):
        chance = 1 - np.array([comb(G - r, k) / comb(G, k) for r in rel_n])
        hit[f"chance@{k}"] = {"all_faulty": float(chance.mean()),
                              "rows_with_relevant_group": float(chance[has_rel].mean())
                              if has_rel.any() else None}
    pert = {}
    for m in METHODS:
        pert[m] = {}
        for mode in ("remove", "keep"):
            per_k = {k: float(np.mean(sum((r["perturb"][m][mode][k] for r in results), [])))
                     for k in KS}
            pert[m][mode] = {"per_k": per_k, "mean_over_k": float(np.mean(list(per_k.values())))}
        pert[m]["changed_top3"] = float(np.mean(sum((r["perturb"][m]["changed_top3"]
                                                     for r in results), [])))
    return {"n_faulty": int(len(explained)), "n_explained": int(explained.sum()),
            "n_with_relevant_group": int(has_rel.sum()), "groups": G,
            "hit": hit, "perturb": pert}


def train_ranking(fold) -> list[str]:
    """Groups ranked by mean explanation share over the fold's training rows."""
    tr = fold["train_index"]
    faulty = fold["data"]["y_detect"][tr] == 1
    model, _, _, groups = explain(fold, fold["X_tr"], rows=faulty)
    score = np.zeros(model.n_groups)
    n = 0
    for _, _, _, _, expl in groups:
        for e in expl:
            for g, w in e.items():
                score[model.group_names.index(g)] += w
            n += 1
    score /= max(n, 1)
    return [model.group_names[i] for i in np.argsort(-score, kind="stable")]


def retrain_test(arch, n_random):
    data = load_data(arch)
    feat_group = np.array([assign_feature_to_group(f) for f in data["feature_names"]])
    rankings = []

    def rank_cb(fold):
        rankings.append(train_ranking(fold))
        return collect_predictions(fold)

    base = run_defaultpp(arch, data=data, fold_callback=rank_cb)
    full = [score_levels(data, r["row"], r["det_pred"], r["cat_pred"], r["rc_pred"])["L3_f1"]
            for r in base["fold_callback_results"]]
    folds = list(zip(base["fold_test_index"], rankings))
    all_idx = np.arange(len(data["y_detect"]))
    rng = np.random.default_rng(0)
    res = {"full": {"L3_mean": float(np.mean(full)), "folds": full}}
    picks = [(f"top{k}", lambda r, k=k: r[:k]) for k in (1, 3, 5)]
    picks += [(f"random3_{i}", lambda r: list(rng.choice(r, 3, replace=False)))
              for i in range(n_random)]
    for label, pick in picks:
        scores, dropped = [], []
        for te, ranking in folds:
            drop = pick(ranking)
            keep = ~np.isin(feat_group, drop)
            tr = np.setdiff1d(all_idx, te)
            s = run_defaultpp(arch, data=subset_features(data, keep),
                              outer_splits=lambda d, tr=tr, te=te: [(tr, te)],
                              fold_callback=collect_predictions)
            r = s["fold_callback_results"][0]
            scores.append(score_levels(data, r["row"], r["det_pred"], r["cat_pred"],
                                       r["rc_pred"])["L3_f1"])
            dropped.append(list(drop))
        res[label] = {"L3_mean": float(np.mean(scores)), "folds": scores,
                      "dropped_groups": dropped}
    rand = [res[f"random3_{i}"]["L3_mean"] for i in range(n_random)]
    res["random3_mean"] = float(np.mean(rand)) if rand else None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["encoder", "decoder"], required=True)
    ap.add_argument("--test", nargs="+", choices=["hit", "perturb", "retrain"],
                    default=["hit", "perturb"])
    ap.add_argument("--n-perm", type=int, default=30)
    ap.add_argument("--n-random", type=int, default=3)
    args = ap.parse_args()
    n_perm = 3 if quick() else args.n_perm
    n_random = 1 if quick() else args.n_random
    out = {}
    if {"hit", "perturb"} & set(args.test):
        s = run_defaultpp(args.arch, fold_callback=lambda fold: analyse_fold(fold, n_perm))
        out.update(merge(s["fold_callback_results"]))
    if "retrain" in args.test:
        out["retrain"] = retrain_test(args.arch, n_random)
    save(out, f"faithfulness_{args.arch}.json")


if __name__ == "__main__":
    main()
