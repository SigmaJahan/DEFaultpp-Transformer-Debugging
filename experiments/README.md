# Experiments

The scripts in this folder evaluate DEFault++ on DEFault-bench, the
benchmark built with `defaultpp-benchmark`. Each script writes a JSON
summary to `results/`, which git ignores. The eleven real-world faults
live in [`realworld_evaluation/`](../realworld_evaluation/REPRODUCTION_SCOPE.md)
as mechanism-level reproductions on synthetic tensors. No script here
scores DEFault++ on them. `llm_localization.py` builds LLM prompts from
those reproductions and scores the answers.

## What the scripts need

| Input | Used by | Where it comes from |
| --- | --- | --- |
| `{arch}_dataset.csv` (DEFault-bench) | all training-based scripts | built with `defaultpp-benchmark`. Point `DEFAULTPP_DATA` at the folder, or put the files in `data/` |
| `{arch}_dataset.reference.csv` | `single_run_vs_delta.py` | written by `defaultpp-benchmark` next to the dataset, with the matched clean runs' features of every row |
| per-configuration status files of the benchmark runner | `benchmark_checks.py thresholds`, `multiplicity` (`--status-dir`) | written by `defaultpp-benchmark --status-dir` (`*.status.json`) |
| CSV with columns `Identifier,config_id` | `benchmark_checks.py thresholds --id-map` (optional) | maps dataset rows to runner configurations, so the script can retrain without the dropped mutants |
| status records of every clean-versus-clean comparison | `benchmark_checks.py clean_fpr` (`--status-dir`) | records with `base_metrics` and `variant_metrics` for all eligible clean pairs, before selection |
| real-fault category shares | `benchmark_checks.py distribution`, `oof_analysis.py` | [`real_fault_shares.json`](real_fault_shares.json) in this folder. `benchmark_checks.py distribution --real` takes a CSV of real faults with a `category` column instead |
| per-category share of faults with silent or latent symptoms | `oof_analysis.py --silent` (optional) | a JSON file `{category: share}` that you supply. Without it the silent/latent-weighted scores are skipped |
| the runner's discard log | `survivors.py` | written by `defaultpp-benchmark` next to the dataset CSV as `<stem>.discarded.jsonl`. The script reads the records with status `survived`, which carry their feature vectors |
| case metadata of the real-world faults, and one model's answers as JSON | `llm_localization.py prompts`, `llm_localization.py score --answers` | [`realworld_evaluation/metadata/`](../realworld_evaluation/metadata/) and [`realworld_evaluation/cases/`](../realworld_evaluation/cases/) in this repository. The answers file maps each case slug to `{"category": ..., "root_cause": ...}` |
| de-identified survey responses and answer key | `developer_study.py` (`--forms` and `--key` override the default paths) | [`developer_study/`](../developer_study/README.md) in this repository |
| a Hugging Face model | `overhead.py`, `fx_visibility.py` | the Hub |

Install the package from the repository root with
`pip install -e "./defaultplusplus[all]"`, which includes `statsmodels`
for `developer_study.py`. `overhead.py` also needs `psutil` on CPU, and
`fx_visibility.py` needs transformers < 5 (it uses
`transformers.utils.fx`). `DEFAULTPP_QUICK=1` runs any training script
with two epochs, two inner folds and no inner grid search, as a fast
check of the code path.

## Scripts

| Script | What it computes |
| --- | --- |
| `common.py` | shared loading, training hooks, scoring, split helpers and statistics used by every other script |
| `baselines.py` | AutoTrainer, DeepDiagnosis, DEFault and DeepFD on their own features. DEFault RF, DeepFD, flat GBDT and flat MLP on the DEFault++ features. ATTNChecker and AtPatch adapted to runtime features |
| `fpg_variants.py` | DEFault++ with the binary FPG, a degree-preserving rewired graph, a random graph, sensitivity-weighted edges and learned (GAT) edge weights |
| `repeated_cv.py` | ten repeated grouped CVs of the full model, and paired fold differences with the corrected repeated-CV t test and Holm adjustment in two families (`ablation` and `edge_weights`) |
| `generalization.py` | leave-one-operator-out scored by operator group (non-cache attention, architecture, KV cache), feature-family removal, leave-one-model-out and leave-one-task-out |
| `benchmark_checks.py` | effect-size thresholds on killed mutants, Benjamini-Hochberg over the sign-flip p-values, the clean-versus-clean false-positive rate, and benchmark versus real-fault category shares |
| `survivors.py` | Level 1 recall of DEFault++ and the baselines on the surviving mutants of the runner's discard log, with Level 2 and Level 3 accuracy for DEFault++ |
| `single_run_vs_delta.py` | DEFault++ trained on single-run features versus differences from each row's matched clean runs (same model, task and seeds), read from `{arch}_dataset.reference.csv` |
| `oof_analysis.py` | level-wise versus cascaded F1, F1 by injected severity, and F1 under real-weighted and silent/latent-weighted category frequencies (`--silent` for the second) |
| `faithfulness.py` | hit@k of the feature-group explanations, removal and retention of top groups, and retraining without the top groups, each against Shapley and random rankings |
| `fx_visibility.py` | which DEForm operators change the `torch.fx` traced model graph, split into parameter-value and forward-path operators |
| `overhead.py` | instrumentation overhead per training step, peak memory and inference cost |
| `llm_localization.py` | prompts for LLM fault localization built from the eleven real-world reproductions (`prompts --out`), and scoring of one model's answers against their labels (`score --answers`) |
| `developer_study.py` | paired tests, GEE, logistic regression with participant-clustered standard errors, sensitivity analysis and expertise strata for the developer study |

The main training and ablation drivers (`train.py` for nested grouped
cross-validation, `evaluate.py` for the full, -FPG, -Sep and -FPG-Sep
models and the prototype-gap ablation) live in
[`defaultplusplus/hierarchical_graph_category_rootcause/`](../defaultplusplus/hierarchical_graph_category_rootcause/README.md).
The real-world reproductions run with `realworld_evaluation/run_benchmarks.py`.

## Shared pieces

`common.py` loads the benchmark, runs DEFault++ through the training
driver's hooks (`data`, `outer_splits`, `adjacency_fn`, `model_hook`,
`fold_callback`), produces per-row predictions, and scores them with
`train.score_levels`, the function behind the training driver's Level 1/2/3
results. Scores are computed per outer fold and averaged over folds.
Pooled scores appear only under a `pooled` label. `common.py` also reads the DEForm operator id and the severity setting of every row, and
holds the split helpers and statistics (paired bootstrap CI, corrected
repeated-CV t test, exact sign-flip test, Holm, Benjamini-Hochberg). Every
script uses the same model, preprocessing and grouped folds as the main
evaluation unless its docstring says otherwise.
