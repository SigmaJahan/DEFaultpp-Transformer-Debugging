"""Single-run features versus differences from the matched clean runs.

DEFault++ diagnoses one run from that run's own measurements. The paired
clean runs are used while building the benchmark, to decide whether a
mutant changed task performance. This script trains the same model on an
alternative input that needs the matched clean runs at diagnosis time:

    x_delta = x_run - x_ref

x_ref is the matched clean execution of each row. For a faulty row it is
the clean runs trained next to the mutant on the same model and task under
the same seeds. For a correct row it is the base runs its clean variant was
tested against. The benchmark runner writes these features, averaged over
seeds, to ``{arch}_dataset.reference.csv`` next to the dataset, one row per
dataset row keyed by ``Identifier``. A missing x_run or x_ref gives a
missing x_delta, and the training driver's fold-wise processing handles
missing values the same way in both representations. The two
representations share one fixed list of outer folds and the same inner
model selection, so only the input differs.

Usage:
    python experiments/single_run_vs_delta.py --arch encoder
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from common import (collect_predictions, fold_level_scores, load_data, load_meta,
                    run_defaultpp, save, stack_predictions)


def delta_representation(arch: str, data: dict) -> dict:
    """Each row minus the features of its matched clean runs."""
    from repo_paths import DATA_ROOT
    path = DATA_ROOT / f"{arch}_dataset.reference.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. defaultpp-benchmark writes it next to "
                                f"{arch}_dataset.csv.")
    ref = pd.read_csv(path).set_index("Identifier")
    ids = load_meta(arch, data)["Identifier"].astype(str)
    missing = sorted(set(ids) - set(ref.index))
    if missing:
        raise KeyError(f"{len(missing)} dataset rows have no matched reference, "
                       f"for example {missing[0]}")
    x_ref = ref.loc[ids, data["feature_names"]].to_numpy(dtype=np.float64)
    new = dict(data)
    new["X"] = (data["X"].astype(np.float64) - x_ref).astype(np.float32)
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["encoder", "decoder"], required=True)
    args = ap.parse_args()
    data = load_data(args.arch)
    delta = delta_representation(args.arch, data)
    folds = list(GroupKFold(5).split(data["X"], data["y_detect"], data["groups"]))
    res = {}
    for name, d in [("single_run", data), ("paired_delta", delta)]:
        s = run_defaultpp(args.arch, data=d, outer_splits=lambda _d: folds,
                          fold_callback=collect_predictions)
        res[name] = fold_level_scores(data, stack_predictions(s))
    save(res, f"single_run_vs_delta_{args.arch}.json")


if __name__ == "__main__":
    main()
