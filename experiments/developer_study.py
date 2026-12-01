"""Analysis of the developer study.

Design: 21 participants, four scenarios (S1-S4), two counterbalanced
survey forms (12 and 9 participants). Each participant answers two
scenarios without help (baseline) and two with the DEFault++ diagnosis,
so the condition is within-subjects, and each scenario appears 12 times
in one condition and 9 times in the other. Each scenario lists four repair
options and an Other field for a free-text answer. An answer is correct
when it is the option that matches the fix from the source issue, or a
free-text answer that states that same fix.

The de-identified responses are in ``developer_study/`` at the repository
root: ``responses_form_a.csv`` and ``responses_form_b.csv``, one row per
participant, and ``answer_key.json``, which gives for each scenario the
correct option and the free-text answers accepted as stating the same fix.
Scenario number and condition are read from the question headers
("Scenario 2: Baseline + DEFault++"), and the confidence question follows
each scenario question.

Analyses:
  design check     participants per form (expected 12 and 9) and scenario
                   appearances per condition
  accuracy and confidence by scenario and condition, and the per-scenario
                   gain (assisted minus baseline accuracy)
  participant-level paired difference: mean, SD, 95% t CI, paired t test,
                   participant bootstrap CI (100,000 resamples), exact
                   sign-flip test, and the Wilcoxon signed-rank test
                   (statistic W and p, with zero_method="wilcox",
                   correction=False, method="approx")
  binomial GEE     correct ~ condition + scenario, exchangeable working
                   correlation, clustered by participant, as an odds ratio
  cluster-robust logistic regression: the same model fit by maximum
                   likelihood with standard errors clustered by participant
  sensitivity      smallest d_z detectable at alpha = 0.05 and 80% power
                   for a two-sided paired t test with N participants
  expertise strata accuracy by prior transformer-debugging experience, by
                   ML/DL experience binned as <= 2 years and >= 3 years,
                   and by the exact experience tiers
  preference       counts for the questions on which condition better
                   supported the decision and which felt faster, and the
                   answer counts of every Likert agreement question

Usage:
    python experiments/developer_study.py
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd
from scipy import stats

from common import REPO, paired_bootstrap_ci, save, sign_flip_pvalue

STUDY = REPO / "developer_study"

CONFIDENCE = {"not confident at all": 1, "not at all confident": 1, "slightly confident": 2,
              "moderately confident": 3, "confident": 4, "very confident": 5}
LIKERT = {"strongly disagree", "disagree", "neutral", "neither agree nor disagree",
          "agree", "strongly agree"}
SCENARIO = re.compile(r"Scenario\s*(\d)\s*[:\-]?\s*(Baseline(?:\s*\+\s*DEFault\+\+)?)", re.I)
EXPECTED_FORM_SIZES = {"A": 12, "B": 9}


def years_tier(text: str) -> str:
    """Exact ML/DL experience tier from the survey answer."""
    t = str(text).lower().replace("–", "-").replace(" ", "")
    if t.startswith("<1") or "lessthan1" in t:
        return "<1"
    if t.startswith(">5") or "morethan5" in t or t.startswith("5+"):
        return ">5"
    if t.startswith("1-2") or t.startswith("1to2"):
        return "1-2"
    if t.startswith("3-5") or t.startswith("3to5"):
        return "3-5"
    return "unknown"


def years_bin(tier: str) -> str:
    return {"<1": "<=2", "1-2": "<=2", "3-5": ">=3", ">5": ">=3"}.get(tier, "unknown")


def read_forms(forms: list[str]) -> list[pd.DataFrame]:
    return [pd.read_csv(p) for p in forms]


def long_format(dfs: list[pd.DataFrame], key: dict) -> pd.DataFrame:
    rows = []
    for form_i, df in enumerate(dfs):
        cols = list(df.columns)
        exp_col = next(c for c in cols if c.startswith("Have you debugged failures"))
        yrs_col = next(c for c in cols if c.startswith("How many years"))
        for ci, c in enumerate(cols):
            m = SCENARIO.search(c)
            if not m or not c.startswith("Based on"):
                continue
            scen = f"S{m.group(1)}"
            assisted = "default++" in m.group(2).lower()
            conf_col = cols[ci + 1]
            options = key[scen]
            for pi, r in df.iterrows():
                tier = years_tier(r[yrs_col])
                answer = str(r[c]).strip()
                is_other = answer in options["accepted_other_answers"]
                rows.append({
                    "participant": r.get("participant", f"{'AB'[form_i]}{pi}"),
                    "form": "AB"[form_i],
                    "scenario": scen, "assisted": int(assisted),
                    "correct": int(answer == options["correct_option"] or is_other),
                    "accepted_other": int(is_other),
                    "confidence": CONFIDENCE.get(str(r[conf_col]).strip().lower()),
                    "debug_experience": str(r[exp_col]).strip(),
                    "years_tier": tier, "years_bin": years_bin(tier),
                })
    return pd.DataFrame(rows)


def paired(diff: np.ndarray) -> dict:
    n = len(diff)
    mean, sd = float(diff.mean()), float(diff.std(ddof=1))
    se = sd / np.sqrt(n)
    q = stats.t.ppf(0.975, n - 1)
    boot = paired_bootstrap_ci(diff, n_boot=100000)
    out = {"n": n, "mean": mean, "sd": sd, "se": float(se),
           "ci95_t": [mean - q * se, mean + q * se],
           "t": float(mean / se) if se > 0 else None, "df": n - 1,
           "p_t": float(stats.ttest_1samp(diff, 0).pvalue) if se > 0 else None,
           "ci95_bootstrap": [boot[1], boot[2]],
           "p_sign_flip_exact": sign_flip_pvalue(diff),
           "improved": int((diff > 0).sum()), "tied": int((diff == 0).sum()),
           "worse": int((diff < 0).sum())}
    if np.any(diff != 0):
        w = stats.wilcoxon(diff, zero_method="wilcox", correction=False, method="approx")
        out.update({"wilcoxon_W": float(w.statistic), "p_wilcoxon": float(w.pvalue)})
    else:
        out.update({"wilcoxon_W": None, "p_wilcoxon": None})
    return out


def gee(df: pd.DataFrame) -> dict:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    m = smf.gee("correct ~ assisted + C(scenario)", "participant", df,
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable()).fit()
    lo, hi = np.exp(m.conf_int().loc["assisted"])
    return {"odds_ratio": float(np.exp(m.params["assisted"])), "ci95": [float(lo), float(hi)],
            "p": float(m.pvalues["assisted"]),
            "working_correlation": float(np.asarray(m.cov_struct.dep_params).ravel()[0])}


def cluster_logit(df: pd.DataFrame) -> dict:
    import statsmodels.formula.api as smf
    groups = pd.factorize(df["participant"])[0]
    m = smf.logit("correct ~ assisted + C(scenario)", df).fit(
        disp=False, cov_type="cluster", cov_kwds={"groups": groups})
    lo, hi = np.exp(m.conf_int().loc["assisted"])
    return {"odds_ratio": float(np.exp(m.params["assisted"])), "ci95": [float(lo), float(hi)],
            "p": float(m.pvalues["assisted"]), "n_clusters": int(groups.max() + 1)}


def sensitivity(n: int) -> float:
    from statsmodels.stats.power import TTestPower
    return float(TTestPower().solve_power(nobs=n, alpha=0.05, power=0.8,
                                          alternative="two-sided"))


def strata(df: pd.DataFrame, col: str) -> list[dict]:
    out = []
    for level, part in df.groupby(col):
        acc = part.groupby("assisted")["correct"].agg(["sum", "size"])
        b = acc.loc[0] if 0 in acc.index else pd.Series({"sum": 0, "size": 0})
        a = acc.loc[1] if 1 in acc.index else pd.Series({"sum": 0, "size": 0})
        out.append({col: level, "participants": int(part["participant"].nunique()),
                    "baseline_correct": int(b["sum"]), "baseline_n": int(b["size"]),
                    "assisted_correct": int(a["sum"]), "assisted_n": int(a["size"]),
                    "gain": (a["sum"] / a["size"] if a["size"] else np.nan)
                    - (b["sum"] / b["size"] if b["size"] else np.nan)})
    return out


def preference_counts(dfs: list[pd.DataFrame]) -> dict:
    """Answer counts of the preference, perceived-speed and Likert questions."""
    out = {"better_support": {}, "faster": {}, "likert": {}}
    for df in dfs:
        for c in df.columns:
            vals = df[c].dropna().astype(str).str.strip()
            if vals.empty:
                continue
            low = c.lower()
            if "better support" in low or "better supported" in low:
                target = out["better_support"]
            elif "faster" in low:
                target = out["faster"]
            elif set(vals.str.lower()) <= LIKERT:
                target = out["likert"].setdefault(c, {})
            else:
                continue
            for v, n in vals.value_counts().items():
                target[v] = target.get(v, 0) + int(n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forms", nargs=2,
                    default=[str(STUDY / "responses_form_a.csv"),
                             str(STUDY / "responses_form_b.csv")])
    ap.add_argument("--key", default=str(STUDY / "answer_key.json"))
    args = ap.parse_args()

    dfs = read_forms(args.forms)
    df = long_format(dfs, json.load(open(args.key)))
    form_sizes = df.groupby("form")["participant"].nunique().to_dict()
    appearances = df.groupby(["scenario", "assisted"]).size().unstack().to_dict()
    design = {"participants_per_form": form_sizes,
              "matches_expected_12_9": form_sizes == EXPECTED_FORM_SIZES,
              "scenario_appearances_by_condition": appearances}
    if not design["matches_expected_12_9"]:
        print(f"warning: form sizes {form_sizes} differ from {EXPECTED_FORM_SIZES}")

    per = df.groupby(["participant", "assisted"])[["correct", "confidence"]].mean().unstack()
    acc_diff = (per[("correct", 1)] - per[("correct", 0)]).to_numpy()
    conf_diff = (per[("confidence", 1)] - per[("confidence", 0)]).dropna().to_numpy()

    by_scen = df.groupby(["scenario", "assisted"]).agg(
        n=("correct", "size"), correct=("correct", "sum"),
        accuracy=("correct", "mean"), confidence=("confidence", "mean")).reset_index()
    acc = by_scen.pivot(index="scenario", columns="assisted", values="accuracy")
    gains = (acc[1] - acc[0]).sort_values(ascending=False).to_dict()

    save({"design": design,
          "overall": df.groupby("assisted")["correct"].agg(["sum", "size", "mean"]).to_dict(),
          "by_scenario": by_scen.to_dict(orient="records"),
          "accepted_other_answers": df.groupby(["scenario", "assisted"])["accepted_other"]
                                      .sum().astype(int).unstack().to_dict(),
          "per_scenario_gain": gains,
          "accuracy_paired": paired(acc_diff),
          "confidence_paired": paired(conf_diff),
          "gee": gee(df),
          "cluster_robust_logit": cluster_logit(df),
          "min_detectable_dz": sensitivity(len(acc_diff)),
          "strata": {"debug_experience": strata(df, "debug_experience"),
                     "ml_dl_years_bin": strata(df, "years_bin"),
                     "ml_dl_years_tier": strata(df, "years_tier")},
          "preference": preference_counts(dfs)}, "developer_study.json")


if __name__ == "__main__":
    main()
