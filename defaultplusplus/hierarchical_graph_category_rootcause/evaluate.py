"""Run the four ablation variants and emit a comparison table plus plots.

Variants:
  full      FPG message passing and the separation loss
  -FPG      no FPG message passing, every other part unchanged
  -Sep      separation loss removed (beta = gamma = 0)
  -FPG-Sep  feature-group encoders, shared projection and prediction heads only

Usage:
    python hierarchical_graph_category_rootcause/evaluate.py --arch encoder
    python hierarchical_graph_category_rootcause/evaluate.py --arch both
"""
import argparse
import json
import pickle
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from repo_paths import RESULTS_ROOT

from train import (JSON_SKIP_KEYS, VARIANT_FILE_SLUGS, load_config, load_data,
                   run_experiment)
from plotting import (
    plot_confusion_matrix,
    plot_training_curves,
    plot_roc_curves,
    plot_explanation_barplot, plot_explanation_heatmap,
    plot_prototype_faithfulness_dynamics,
    plot_prototype_margin_dynamics,
    plot_prototype_utilization_dynamics,
    plot_prototype_drift_dynamics,
    plot_prototype_assignment_heatmap,
    plot_prototype_separation_matrix,
    plot_group_ablation_faithfulness,
    plot_prototype_case_panels,
    plot_category_conditioned_fpg_route,
    plot_prototype_trajectory_map,
    plot_signature_delta_heatmap,
)

DEFAULT_RESULTS_DIR = RESULTS_ROOT / "hierarchical_graph_category_rootcause"


ABLATION_VARIANTS = [
    {"name": "full",     "use_graph": True,  "use_sep": True},
    {"name": "-FPG",     "use_graph": False, "use_sep": True},
    {"name": "-Sep",     "use_graph": True,  "use_sep": False},
    {"name": "-FPG-Sep", "use_graph": False, "use_sep": False},
]


def _strip_plot_data(summary):
    """JSON-serializable copy of a summary without arrays and callback results."""
    return {k: v for k, v in summary.items() if k not in JSON_SKIP_KEYS}


def run_full_ablation(arch, config=None, results_dir=None):
    """Run the four ablation variants for one architecture."""
    config = config or {}
    results_dir = Path(results_dir) if results_dir is not None else DEFAULT_RESULTS_DIR
    results = {}

    for variant in ABLATION_VARIANTS:
        print(f"\n{'#'*70}")
        print(f"# ABLATION: {arch.upper()} -- {variant['name']}")
        print(f"{'#'*70}")

        summary = run_experiment(
            arch,
            use_graph=variant["use_graph"],
            use_sep=variant["use_sep"],
            config=config,
        )
        results[variant["name"]] = summary

        # Save individual result (JSON-safe)
        slug = VARIANT_FILE_SLUGS[variant["name"]]
        out_file = results_dir / f"{arch}_{slug}.json"
        with open(out_file, "w") as f:
            json.dump(_strip_plot_data(summary), f, indent=2)
        print(f"  Saved -> {out_file}")

        artifact_file = results_dir / f"{arch}_{slug}_artifacts.pkl"
        with open(artifact_file, "wb") as f:
            pickle.dump(summary, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Saved -> {artifact_file}")

    return results


def build_comparison_table(results, arch):
    """Comparison table across the variants."""
    rows = []
    for variant_name, summary in results.items():
        row = {
            "variant": variant_name,
            "graph": summary.get("use_graph", False),
            "sep": summary.get("use_sep", False),
            "level1_auroc": summary["stage1_detection_auroc"]["mean"],
            "level1_f1": summary["stage1_detection_f1"]["mean"],
            "level2_cat_f1": summary["stage2_category_f1"]["mean"],
            "level3_rc_pred": summary["stage3_rc_pred_cat_macro"]["mean"],
        }
        rows.append(row)
    return rows


def print_table(rows, arch):
    """Print the ablation comparison table."""
    print(f"\n{'='*90}")
    print(f"  ABLATION TABLE -- {arch.upper()}")
    print(f"{'='*90}")
    header = (f"{'Variant':<14} {'Graph':>5} {'Sep':>5} "
              f"{'L1-AUROC':>9} {'L1-F1':>7} "
              f"{'L2-F1':>9} {'L3-F1':>12}")
    print(header)
    print("-" * 92)
    for r in rows:
        g = "Y" if r["graph"] else "N"
        s = "Y" if r["sep"] else "N"
        print(f"{r['variant']:<14} {g:>5} {s:>5} "
              f"{r['level1_auroc']:>9.4f} {r['level1_f1']:>7.4f} "
              f"{r['level2_cat_f1']:>9.4f} {r['level3_rc_pred']:>12.4f}")
    print(f"{'='*90}")


def generate_all_plots(results, arch, category_names, results_dir=None):
    """Figures for the full model. Variant comparisons stay in the table."""
    results_dir = Path(results_dir) if results_dir is not None else DEFAULT_RESULTS_DIR
    fig_dir = results_dir / "figures" / arch
    fig_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n  Generating plots -> {fig_dir}/")

    # ── Collect fold-0 data from each variant ────────────────────────────
    fold0_data = {}
    for vname, summary in results.items():
        if "fold_plot_data" in summary and len(summary["fold_plot_data"]) > 0:
            fold0_data[vname] = summary["fold_plot_data"][0]

    proposed = "full" if "full" in fold0_data else list(fold0_data.keys())[-1]
    data_meta = load_data(arch)
    rootcause_local_labels = data_meta["rootcause_local_labels"]
    category_to_rootcauses = data_meta["category_to_rootcauses"]

    def rc_names_for(cat_name):
        local_map = rootcause_local_labels.get(cat_name, {})
        local_to_name = {}
        for gi, rc_name in category_to_rootcauses.get(cat_name, []):
            li = local_map.get(gi)
            if li is not None:
                local_to_name[li] = rc_name
        if not local_to_name:
            return []
        return [local_to_name.get(i, f"RC-{i}") for i in range(max(local_to_name) + 1)]

    # ── 1. Training dynamics (proposed method) ───────────────────────────
    #    Train vs val loss + per-component loss breakdown
    if proposed in results:
        summary_p = results[proposed]
        curves_list = summary_p.get("fold_training_curves", [])
        if curves_list and curves_list[0]:
            tc = curves_list[0]
            epochs = tc.get("epochs", [])
            if len(epochs) > 2:
                # 1a. Train vs val loss (overfitting check)
                plot_training_curves(
                    {proposed: tc}, fig_dir / "train_val_loss",
                    metric_name="Val metric")
                print("    train_val_loss")
                plot_prototype_faithfulness_dynamics(
                    {proposed: tc}, fig_dir / "prototype_faithfulness_dynamics")
                print("    prototype_faithfulness_dynamics")
                plot_prototype_margin_dynamics(
                    {proposed: tc}, fig_dir / "prototype_margin_dynamics")
                print("    prototype_margin_dynamics")
                plot_prototype_utilization_dynamics(
                    {proposed: tc}, fig_dir / "prototype_utilization_dynamics")
                print("    prototype_utilization_dynamics")
                plot_prototype_drift_dynamics(
                    {proposed: tc}, fig_dir / "prototype_drift_dynamics")
                print("    prototype_drift_dynamics")

    # ── 2. Confusion matrix (proposed method) ────────────────────────────
    if proposed in fold0_data:
        pd_ = fold0_data[proposed]
        faulty = pd_["faulty_mask"]
        if faulty.sum() > 50:
            y_true = pd_["y_category_true"][faulty]
            y_pred = pd_["y_category_pred"][faulty]
            valid = y_pred >= 0
            if valid.sum() > 50:
                plot_confusion_matrix(
                    y_true[valid], y_pred[valid], category_names,
                    title=None,
                    path=fig_dir / "confusion_category",
                    normalize=True)
                print("    confusion_category")

    # ── 3. ROC curve (proposed method) ───────────────────────────────────
    if proposed in fold0_data:
        pd_ = fold0_data[proposed]
        if "y_detect_true" in pd_ and "y_detect_score" in pd_:
            if len(np.unique(pd_["y_detect_true"])) > 1:
                roc_data = {proposed: {
                    "y_true": pd_["y_detect_true"],
                    "y_score": pd_["y_detect_score"],
                }}
                plot_roc_curves(roc_data, fig_dir / "roc_detection",
                                title=None)
                print("    roc_detection")

    # ── 4. FPG-based explanation plots (proposed method) ─────────────────
    if proposed in fold0_data:
        pd_ = fold0_data[proposed]
        group_names = pd_.get("group_names", [])
        explanations = pd_.get("explanations", {})
        rc_labels_data = pd_.get("rc_labels", {})
        rc_group_embeddings = pd_.get("rc_group_embeddings", {})
        rc_group_labels = pd_.get("rc_group_labels", {})
        prototype_snapshots = results[proposed].get("fold_training_curves", [{}])[0].get("embedding_snapshots", [])

        if explanations and group_names:
            for cat_name in explanations:
                expls = explanations[cat_name]
                if not expls or len(expls) < 5:
                    continue

                # Per-category explanation barplot
                plot_explanation_barplot(
                    expls, group_names, cat_name,
                    path=fig_dir / f"explain_{cat_name}",
                    top_k=8)
                print(f"    explain_{cat_name}")

                # Per-root-cause explanation heatmap
                if cat_name in rc_labels_data:
                    rc_labs = rc_labels_data[cat_name]
                    expls_by_rc = {}
                    for expl, lab in zip(expls, rc_labs):
                        expls_by_rc.setdefault(int(lab), []).append(expl)
                    if len(expls_by_rc) >= 2:
                        rc_names_list = rc_names_for(cat_name)
                        if not rc_names_list:
                            rc_names_list = [f"RC-{i}" for i in range(max(rc_labs) + 1)]
                        plot_explanation_heatmap(
                            expls_by_rc, group_names, cat_name, rc_names_list,
                            path=fig_dir / f"explain_heatmap_{cat_name}",
                            top_k=8)
                        print(f"    explain_heatmap_{cat_name}")
                        plot_signature_delta_heatmap(
                            expls_by_rc, group_names, cat_name, rc_names_list,
                            path=fig_dir / f"signature_delta_heatmap_{cat_name}",
                            top_k=8)
                        print(f"    signature_delta_heatmap_{cat_name}")

                if cat_name in rc_group_embeddings and cat_name in rc_group_labels:
                    rc_names_list = rc_names_for(cat_name)
                    plot_prototype_trajectory_map(
                        prototype_snapshots,
                        rc_group_embeddings,
                        rc_group_labels,
                        rc_names_list,
                        cat_name,
                        path=fig_dir / f"prototype_trajectory_map_{cat_name}",
                    )
                    print(f"    prototype_trajectory_map_{cat_name}")

        assignment = pd_.get("assignment_matrices", {})
        for cat_name, matrix in assignment.items():
            rc_names_list = rc_names_for(cat_name)
            plot_prototype_assignment_heatmap(
                matrix, rc_names_list, fig_dir / f"prototype_assignment_heatmap_{cat_name}")
            print(f"    prototype_assignment_heatmap_{cat_name}")

        separation = pd_.get("separation_matrices", {})
        for cat_name, matrix in separation.items():
            rc_names_list = rc_names_for(cat_name)
            plot_prototype_separation_matrix(
                matrix, rc_names_list, fig_dir / f"prototype_separation_matrix_{cat_name}")
            print(f"    prototype_separation_matrix_{cat_name}")

        ablation = pd_.get("group_ablation_faithfulness", {})
        if ablation:
            plot_group_ablation_faithfulness(
                ablation, fig_dir / "group_ablation_faithfulness")
            print("    group_ablation_faithfulness")

        cases = pd_.get("case_panels", [])
        if cases:
            plot_prototype_case_panels(cases, group_names, fig_dir / "prototype_case_panels")
            print("    prototype_case_panels")

        routes = pd_.get("category_conditioned_routes", {})
        for cat_name, route_case in routes.items():
            plot_category_conditioned_fpg_route(
                route_case, group_names, fig_dir / f"category_conditioned_fpg_route_{cat_name}")
            print(f"    category_conditioned_fpg_route_{cat_name}")


def main():
    ap = argparse.ArgumentParser(description="Run the ablation variants")
    ap.add_argument("--arch", choices=["encoder", "decoder", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=150, help="Upper bound on epochs")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--output", default=None, help="Override output directory")
    ap.add_argument("--no-plots", action="store_true", help="Skip plot generation")
    args = ap.parse_args()

    config = load_config()
    config["epochs"] = args.epochs
    config["batch_size"] = args.batch_size

    results_dir = Path(args.output) if args.output else DEFAULT_RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)

    archs = ["encoder", "decoder"] if args.arch == "both" else [args.arch]
    all_tables = {}

    for arch in archs:
        results = run_full_ablation(arch, config, results_dir=results_dir)

        # Extract category names from first variant
        first_summary = next(iter(results.values()))
        category_names = list(first_summary.get("stage2_per_category_f1", {}).keys())

        table = build_comparison_table(results, arch)
        all_tables[arch] = table
        print_table(table, arch)

        # Generate plots
        if not args.no_plots:
            try:
                generate_all_plots(results, arch, category_names, results_dir=results_dir)
            except Exception as exc:
                traceback.print_exc()
                print(f"\n  WARNING: plot generation failed for {arch}: "
                      f"{type(exc).__name__}: {exc}. Continuing without plots.",
                      file=sys.stderr)

    # Save combined ablation table (JSON-safe)
    combined = {
        arch: {
            "table": table,
            "timestamp": datetime.now().isoformat(),
        }
        for arch, table in all_tables.items()
    }
    combined_file = results_dir / "full_ablation_table.json"
    with open(combined_file, "w") as f:
        json.dump(combined, f, indent=2)
    print(f"\n  Full ablation table saved -> {combined_file}")


if __name__ == "__main__":
    main()
