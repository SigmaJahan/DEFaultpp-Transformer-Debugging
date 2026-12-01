"""FPG topology and edge-weight variants.

The group-level FPG is a directed graph. An arc i -> j exists when a
component of group i feeds a component of group j, and
every group keeps a self-loop. All variants keep the self-loops, use the
same folds and hyperparameters as the full model, and differ only in the
arcs or arc weights that message passing uses:

  binary       the default FPG (binary adjacency, row-normalized by the
               aggregator)
  rewired      same nodes and arc count, arcs rewired by directed
               degree-preserving swaps (a->b, c->d becomes a->d, c->b,
               rejecting self-loops and duplicate arcs), so every group
               keeps its in-degree and out-degree (Maslov and Sneppen)
  random       directed Erdos-Renyi graph G(n, m) with m arcs drawn
               uniformly from the n(n-1) ordered pairs of distinct groups,
               where m is the arc count of the FPG
  sensitivity  sensitivity-weighted edges. Each FPG arc i -> j gets
               the weight |Spearman rho| between the scores of groups i
               and j over the rows the model is fit on. A group's score
               for a row is the mean of that group's features after each
               feature is standardized to zero mean and unit variance on
               those rows. Non-arcs stay at zero and self-loops at one.
  learned      learned edge weights (GAT). Each round computes
               per-sample attention coefficients over the FPG neighbors of
               every group in the style of GAT (Velickovic et al. 2018).
               With W_t the round's message transform and a_t a learned
               vector, e_gj = LeakyReLU(a_t . [W_t h_g || W_t h_j]),
               alpha_gj is the softmax of e_gj over the arcs of g (self-loop
               included), and h_g <- ReLU(sum_j alpha_gj W_t h_j). The
               coefficients are masked to the FPG support, so no new arcs
               appear.

The full model, -FPG, -Sep and -FPG-Sep variants come
from ``hierarchical_graph_category_rootcause/evaluate.py``. Paired
comparisons with Holm-adjusted p-values (binary versus each variant) come
from ``repeated_cv.py``.

Usage:
    python experiments/fpg_variants.py --arch encoder --variants rewired random
    python experiments/fpg_variants.py --arch decoder --variants sensitivity learned
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (collect_predictions, fold_level_scores, load_data, run_defaultpp, save,
                    stack_predictions)
from train import build_adjacency


def _arcs(adj: np.ndarray) -> list[tuple[int, int]]:
    """Directed off-diagonal arcs (i, j) with adj[i, j] > 0."""
    a = np.asarray(adj) > 0
    np.fill_diagonal(a, False)
    return [(int(i), int(j)) for i, j in zip(*np.nonzero(a))]


def _with_self_loops(arcs, n) -> np.ndarray:
    out = np.zeros((n, n), dtype=np.float32)
    for i, j in arcs:
        out[i, j] = 1.0
    np.fill_diagonal(out, 1.0)
    return out


def rewire_directed(arcs, seed: int, n_swaps: int | None = None):
    """Directed degree-preserving rewiring by repeated arc swaps."""
    rng = np.random.default_rng(seed)
    e = list(arcs)
    present = set(e)
    for _ in range(n_swaps or 100 * len(e)):
        if len(e) < 2:
            break
        i, j = rng.choice(len(e), 2, replace=False)
        (a, b), (c, d) = e[i], e[j]
        new1, new2 = (a, d), (c, b)
        if a == d or c == b or new1 in present or new2 in present:
            continue
        present -= {e[i], e[j]}
        present |= {new1, new2}
        e[i], e[j] = new1, new2
    return e


def rewired_fn(seed: int):
    def fn(arch, group_names, *_):
        adj = build_adjacency(arch, group_names)
        return _with_self_loops(rewire_directed(_arcs(adj), seed), len(group_names))
    return fn


def random_fn(seed: int):
    def fn(arch, group_names, *_):
        adj = build_adjacency(arch, group_names)
        n = len(group_names)
        pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
        pick = np.random.default_rng(seed).choice(len(pairs), len(_arcs(adj)), replace=False)
        return _with_self_loops([pairs[k] for k in pick], n)
    return fn


def sensitivity_fn(arch, group_names, X_train, group_indices):
    """FPG arcs weighted by the dependence between the two groups' scores
    on the rows the model is fit on (see the module docstring)."""
    from scipy.stats import spearmanr
    X = np.nan_to_num(np.asarray(X_train, dtype=np.float64))
    sd = X.std(axis=0)
    Z = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    scores = np.stack([Z[:, group_indices[g]].mean(axis=1) if len(group_indices.get(g, []))
                       else np.zeros(len(Z)) for g in group_names], axis=1)
    rho = np.atleast_2d(np.abs(np.nan_to_num(spearmanr(scores).statistic)))
    w = (build_adjacency(arch, group_names) > 0).astype(np.float32) * rho.astype(np.float32)
    np.fill_diagonal(w, 1.0)
    return w


class GATAggregator(nn.Module):
    """GAT-style message passing restricted to the FPG support."""

    def __init__(self, base):
        super().__init__()
        self.register_buffer("mask", (base.adj > 0).float())
        self.W_msg, self.dropout, self.n_rounds = base.W_msg, base.dropout, base.n_rounds
        hidden = base.W_msg[0].in_features
        self.att = nn.ParameterList([nn.Parameter(torch.randn(2 * hidden) * hidden ** -0.5)
                                     for _ in range(self.n_rounds)])

    def coefficients(self, h, t):
        """Per-sample attention coefficients (batch, G, G) of round t."""
        wh = self.W_msg[t](h)
        d = wh.shape[-1]
        own = wh @ self.att[t][:d]          # (B, G), term of group g
        nbr = wh @ self.att[t][d:]          # (B, G), term of neighbor j
        e = F.leaky_relu(own.unsqueeze(2) + nbr.unsqueeze(1), 0.2)
        e = e.masked_fill(self.mask.unsqueeze(0) == 0, float("-inf"))
        return torch.softmax(e, dim=-1), wh

    def forward(self, h):
        for t in range(self.n_rounds):
            alpha, wh = self.coefficients(h, t)
            h = self.dropout(F.relu(torch.einsum("bgj,bjd->bgd", alpha, wh)))
        return h


def learned_hook(model):
    if getattr(model, "aggregator", None) is not None:
        model.aggregator = GATAggregator(model.aggregator)
    return model


def variant_hooks(seed: int = 0) -> dict:
    return {
        "binary": {},
        "rewired": {"adjacency_fn": rewired_fn(seed)},
        "random": {"adjacency_fn": random_fn(seed)},
        "sensitivity": {"adjacency_fn": sensitivity_fn},
        "learned": {"model_hook": learned_hook},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["encoder", "decoder"], required=True)
    ap.add_argument("--variants", nargs="+",
                    default=["binary", "rewired", "random", "sensitivity", "learned"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = load_data(args.arch)
    hooks = variant_hooks(args.seed)
    results = {}
    for v in args.variants:
        s = run_defaultpp(args.arch, data=data, fold_callback=collect_predictions, **hooks[v])
        results[v] = fold_level_scores(data, stack_predictions(s))
    save(results, f"fpg_variants_{args.arch}.json")


if __name__ == "__main__":
    main()
