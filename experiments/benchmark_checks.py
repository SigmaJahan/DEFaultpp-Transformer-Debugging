"""Checks on how DEFault-bench selects its mutants and clean variants.

Input for the first three checks is the directory of per-configuration
status files of the benchmark runner (``{config_id}.status.json``).
``benchmark.runner`` writes a flat record (``operator_id``, ``model``,
``task``, ``severity``, ``status``, ``p_value``, ``killed``,
``clean_metrics``, ``faulty_metrics``), and
``DatasetWriter.append_status`` nests the configuration under
``config``. Both layouts are read. Only verified configurations enter
the checks: ``status == "ok"`` (or no ``rejected_reason`` in the nested
layout), which excludes configurations that failed structural
verification, crashed or produced a non-finite metric.

  thresholds   how many killed mutants survive an extra effect-size
               requirement: Cohen's d_z >= 0.2 or 0.5 on the five paired
               seed differences, or a relative change >= 5%. With
               ``--id-map`` (CSV: Identifier,config_id) the script also
               retrains DEFault++ without the dropped mutants. Each base
               model (model-task pair) then also loses as many clean rows
               as it lost killed mutants, chosen at random, so the k clean
               variants per base model still match the k
               killed mutants that remain.
  multiplicity Benjamini-Hochberg at q = 0.05 over the one-sided
               sign-flip p-values, with one family per
               architecture and one family over all configurations. With
               five seeds the smallest p-value is 1/32.
  clean_fpr    false-positive rate of the killing test on clean-versus-
               clean pairs. The rate is the number of flagged pairs over all
               eligible clean pairs, before any clean variant is selected. The input is a
               directory of status files of clean-versus-clean comparisons
               (records with ``base_metrics`` and ``variant_metrics``).
               The benchmark runner (``benchmark/cli.py``) persists the
               p-value of a clean variant only for the retained variants,
               in the ``p_value`` column of the correct rows of the
               dataset CSV, so that CSV alone cannot give this rate: every
               flagged pair is missing from it. The status records must
               cover every eligible clean pair, including the flagged ones.
  distribution category shares of the attention-category killed mutants
               versus the attention faults of the real-fault study.
               ``--arch both`` pools the two architectures, and the output
               gives the number of benchmark mutants counted
               (``n_bench``). The real shares and their fault count come
               from ``real_fault_shares.json`` unless ``--real`` gives a
               CSV of real faults with a ``category`` column.

Usage:
    python experiments/benchmark_checks.py thresholds --status-dir runs/status
    python experiments/benchmark_checks.py multiplicity --status-dir runs/status
    python experiments/benchmark_checks.py clean_fpr --status-dir runs/clean_status
    python experiments/benchmark_checks.py distribution --arch both
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import benjamini_hochberg, load_meta, save
from defaultplusplus.deform.validation import sign_flip_permutation_test

ATTENTION_CATEGORIES = ["masking", "qkv", "kernel", "score", "positional",
                        "kv_cache", "variant"]
REAL_FAULT_SHARES = Path(__file__).with_name("real_fault_shares.json")
HIGHER_IS_BETTER = {"encoder": True, "decoder": False}  # accuracy vs log-perplexity
GLUE = {"sst2", "qnli", "rte", "mrpc", "qqp"}
ALPHA = 0.05


def _verified(s: dict) -> bool:
    if "status" in s:
        return s["status"] == "ok"
    return not s.get("rejected_reason")


def read_status(status_dir: str) -> pd.DataFrame:
    rows = []
    for p in sorted(Path(status_dir).glob("*.status.json")):
        s = json.loads(p.read_text())
        cfg = s.get("config") or s.get("variant") or s
        task = str(cfg.get("task", "")).lower()
        rows.append({
            "config_id": s.get("config_id") or p.name.removesuffix(".status.json"),
            "model": cfg.get("model"), "task": task,
            "operator_id": cfg.get("operator_id"),
            "arch": "encoder" if task in GLUE else "decoder",
            "clean": s.get("clean_metrics") or s.get("base_metrics"),
            "faulty": s.get("faulty_metrics") or s.get("variant_metrics"),
            "p_value": s.get("p_value"), "killed": s.get("killed"),
            "verified": _verified(s),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"no *.status.json files in {status_dir}")
    print(f"{len(df)} status files, {int(df['verified'].sum())} verified")
    return df[df["verified"]].reset_index(drop=True)


def degradation(row) -> np.ndarray:
    """Per-seed paired differences, signed so that positive = worse."""
    c, f = np.asarray(row["clean"], float), np.asarray(row["faulty"], float)
    return (c - f) if HIGHER_IS_BETTER[row["arch"]] else (f - c)


def thresholds(df: pd.DataFrame, id_map: str | None) -> dict:
    killed = df[df["killed"] == True].copy()  # noqa: E712
    d = killed.apply(degradation, axis=1)
    killed["d_z"] = d.map(lambda x: x.mean() / x.std(ddof=1) if x.std(ddof=1) > 0
                          else (np.inf if x.mean() > 0 else 0.0))
    killed["rel"] = killed.apply(lambda r: abs(np.mean(r["faulty"]) - np.mean(r["clean"]))
                                 / max(abs(np.mean(r["clean"])), 1e-12), axis=1)
    rules = {"none": np.ones(len(killed), bool), "d_z>=0.2": killed["d_z"] >= 0.2,
             "d_z>=0.5": killed["d_z"] >= 0.5, "relative>=5%": killed["rel"] >= 0.05}
    out = {}
    for name, keep in rules.items():
        keep = np.asarray(keep)
        out[name] = {"retained": int(keep.sum()), "dropped": int((~keep).sum()),
                     "retained_by_arch": killed[keep].groupby("arch").size().to_dict()}
        if id_map:
            out[name]["scores"] = retrain_without(killed.loc[~keep, "config_id"], id_map)
    return out


def retrain_without(dropped_configs, id_map: str) -> dict:
    from common import (collect_predictions, fold_level_scores, load_data, run_defaultpp,
                        stack_predictions, subset_rows)
    ids = pd.read_csv(id_map)
    drop_ids = set(ids.loc[ids["config_id"].isin(set(dropped_configs)), "Identifier"])
    rng = np.random.RandomState(0)
    res = {}
    for arch in ("encoder", "decoder"):
        data = load_data(arch)
        meta = load_meta(arch, data)
        drop = meta["Identifier"].isin(drop_ids).to_numpy() & (data["y_detect"] == 1)
        drop_clean, shortfall = [], 0
        for g in np.unique(data["groups"][drop]):
            k = int((drop & (data["groups"] == g)).sum())
            pool = np.where((data["groups"] == g) & (data["y_detect"] == 0))[0]
            take = min(k, len(pool))
            shortfall += k - take
            drop_clean += list(rng.choice(pool, take, replace=False))
        keep = np.setdiff1d(np.where(~drop)[0], np.asarray(drop_clean, dtype=int))
        sub = subset_rows(data, keep)
        s = run_defaultpp(arch, data=sub, fold_callback=collect_predictions)
        res[arch] = {"dropped_faulty": int(drop.sum()), "dropped_clean": len(drop_clean),
                     "clean_shortfall": shortfall,
                     **fold_level_scores(sub, stack_predictions(s))}
    return res


def _bh_family(p: np.ndarray, killed: np.ndarray) -> dict:
    rej = benjamini_hochberg(p, ALPHA)
    order = np.sort(p)
    k = int(rej.sum())
    return {"n_configs": int(len(p)), "nominal_killed": int(killed.sum()),
            "bh_rejected": k, "bh_rejected_among_killed": int((rej & killed).sum()),
            "bh_cutoff": float(ALPHA * k / len(p)) if k else None,
            "cutoff_at_rank_of_killed": (float(ALPHA * killed.sum() / len(p))
                                         if killed.sum() else None),
            "p_at_rank_of_killed": (float(order[killed.sum() - 1]) if killed.sum() else None)}


def multiplicity(df: pd.DataFrame) -> dict:
    out = {"alpha": ALPHA, "smallest_possible_p": 1 / 32}
    for name, part in [("encoder", df[df.arch == "encoder"]),
                       ("decoder", df[df.arch == "decoder"]), ("all", df)]:
        p = part["p_value"].astype(float).to_numpy()
        out[name] = _bh_family(p, (part["killed"] == True).to_numpy())  # noqa: E712
    return out


def clean_fpr(df: pd.DataFrame) -> dict:
    out = {}
    for name, part in [("encoder", df[df.arch == "encoder"]),
                       ("decoder", df[df.arch == "decoder"]), ("all", df)]:
        flagged = np.array([sign_flip_permutation_test(r["clean"], r["faulty"],
                                                       HIGHER_IS_BETTER[r["arch"]]) < ALPHA
                            for _, r in part.iterrows()], dtype=bool)
        out[name] = {"eligible_pairs": int(len(flagged)), "flagged": int(flagged.sum()),
                     "false_positive_rate": float(flagged.mean()) if len(flagged) else None}
    return out


def distribution(arch: str, real_csv: str | None) -> dict:
    archs = ["encoder", "decoder"] if arch == "both" else [arch]
    cats = []
    for a in archs:
        meta = load_meta(a)
        f = meta[(meta["label"] == "faulty") & meta["fault_category"].isin(ATTENTION_CATEGORIES)]
        cats.append(f["fault_category"])
    bench = pd.concat(cats).value_counts(normalize=True)
    n_bench = int(sum(len(c) for c in cats))
    if real_csv:
        real = pd.read_csv(real_csv)
        real = real[real["category"].isin(ATTENTION_CATEGORIES)]
        shares, n_real = real["category"].value_counts(normalize=True).to_dict(), len(real)
    else:
        ref = json.loads(REAL_FAULT_SHARES.read_text())
        shares, n_real = ref["shares"], int(ref["n_faults"])
    rows = {c: {"real_pct": 100 * shares.get(c, 0.0), "bench_pct": 100 * bench.get(c, 0.0),
                "difference": 100 * (bench.get(c, 0.0) - shares.get(c, 0.0))}
            for c in ATTENTION_CATEGORIES}
    return {"archs": archs, "n_real": n_real, "n_bench": n_bench, "categories": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["thresholds", "multiplicity", "clean_fpr", "distribution"])
    ap.add_argument("--status-dir")
    ap.add_argument("--id-map")
    ap.add_argument("--arch", choices=["encoder", "decoder", "both"], default="both")
    ap.add_argument("--real")
    a = ap.parse_args()
    if a.check == "distribution":
        save(distribution(a.arch, a.real), f"benchmark_distribution_{a.arch}.json")
        return
    if not a.status_dir:
        ap.error(f"{a.check} needs --status-dir")
    df = read_status(a.status_dir)
    fn = {"thresholds": lambda: thresholds(df, a.id_map),
          "multiplicity": lambda: multiplicity(df), "clean_fpr": lambda: clean_fpr(df)}[a.check]
    save(fn(), f"benchmark_{a.check}.json")


if __name__ == "__main__":
    main()
