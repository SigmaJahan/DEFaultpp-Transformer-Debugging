# DEFault++ diagnostic model: training and evaluation

This folder trains and evaluates the DEFault++ diagnostic model with nested grouped cross-validation over model-task pairs.

## Architecture

```
Feature vector (1,600 encoder, 1,705 decoder features before filtering)
    |
    v
Feature-group encoders: one two-layer MLP per group, h = 32
    |  H in R^{G x h}, G = 12 (encoder) or 13 (decoder)
    v
FPG message passing: H' = ReLU(A_hat H W_msg), 3 rounds
    |  A_hat: binary group-level FPG with self-loops, row-normalized
    v
Projection W_proj: vec(H) -> z_proj in R^64
    |
    +--> z_proj --> Level 1 detection head (two-layer MLP, 2 classes)
    |           --> Level 2 category head (two-layer MLP, 11 or 12 classes)
    |           --> per-category root-cause heads (trained with L_rc)
    |
    +--> H      --> Level 3 prototypical classifier: nearest root-cause
                    prototype within the predicted category, and the
                    feature-group explanation
```

Each category has 2 to 5 root causes. A prototype is the mean group embedding of the training samples of one root cause. The Level 3 prediction comes from the prototypical classifier. The root-cause heads contribute only to training.

The -FPG and -FPG-Sep variants build the same model without message passing. They keep the feature-group encoders, the projection and the heads.

## Losses

```
L = L_detect + alpha * L_cat + lambda_rc * L_rc + L_sep        alpha = lambda_rc = 1.0
L_sep = beta * L_ctr + gamma * L_pm                             beta = 0.5, gamma = 0.3
```

| Loss | Rows | Definition |
|------|------|------------|
| L_detect | all | unweighted cross-entropy, faulty vs correct (balanced by construction) |
| L_cat | faulty | cross-entropy over categories with inverse-frequency class weights |
| L_rc | faulty, per true category | cross-entropy over that category's root causes with inverse-frequency class weights |
| L_ctr | faulty, per true category | supervised contrastive term on vec(H), averaged over positive pairs, tau = 0.1 |
| L_pm | faulty | prototype matching against the training-set prototypes, tau_p = 0.1 |

Class weights are computed on the training rows of each fold. The prototypes used by L_pm are recomputed from the training rows after every epoch.

## Training protocol

1. Outer loop: 5-fold GroupKFold over model-task pairs (20 encoder pairs, 12 decoder pairs).
2. Inner loop: StratifiedGroupKFold (5 folds) over the pairs of the outer training rows. Feature processing is fit on each inner training fold. Every grid point is trained on each inner training fold with early stopping on its inner validation fold, and the grid point with the best mean inner score is selected. The grid is the number of message-passing rounds in {1, ..., 5} (`hparam_grid` in `configs/base.yaml`). The other hyperparameters are not searched and keep their default values from `configs/base.yaml`.
3. Refit: the selected configuration is trained on the outer training rows, with one inner group fold held out as the validation split for early stopping, and is evaluated on the outer test fold. The selected configuration of each fold is stored in `fold_selected_config`.
4. Optimization: Adam, learning rate 1e-3, weight decay 1e-4, batch size 256, up to 150 epochs, early stopping with a patience of 20 epochs. The selection score is the mean of the Level 1, 2 and 3 F1 on the validation split.
5. One StandardScaler is fit on the training rows of each fold and is used for its training rows, its validation rows, its prototypes and the test rows.

Setting `DEFAULTPP_QUICK` or `tune_hyperparameters: False` uses a one-point grid at the default values and skips the inner loop. `train.py --no-tune` does the same.

## Data

`load_data` reads `{arch}_dataset.csv`. Faulty runs are killed mutants. A row labeled faulty with `killed = 0` would be a surviving mutant, and such rows are dropped. Groups are the columns in `cv.group_key`, the `model_name` and `dataset_name` values that the benchmark CLI writes. The decoder data has 12 model-task pairs. Root causes are indexed by (category, root cause) pairs.

## Evaluation

`score_levels` in `train.py` computes all three levels:

- Level 1: binary precision, recall and F1 over all test rows.
- Level 2: macro precision, recall and F1 over the categories, on the truly faulty test rows.
- Level 3: macro precision, recall and F1 over the root causes, on the truly faulty test rows. A row is correct only when both its predicted category and its predicted root cause are correct. A row with a wrong category is an error for its true root cause.
- Cascaded Level 2 and Level 3: a faulty row missed at Level 1 also counts as an error at Levels 2 and 3.

Explanations and the group ablation route each faulty test row by its predicted category. The ablation fixes the predicted prototype and its nearest alternative and removes the d_g terms of the removed groups from both distances.

## Files

| File | Contents |
|------|----------|
| `model.py` | re-export of `defaultplusplus.diagnosis.model.HierarchicalDiagnosisModel` |
| `losses.py` | the four loss terms and inverse-frequency class weights |
| `train.py` | `load_data`, `build_adjacency`, `train_one_fold`, `score_levels`, `evaluate_one_fold`, `run_experiment` |
| `evaluate.py` | runs full, -FPG, -Sep and -FPG-Sep, prints the comparison table and draws the figures |
| `plotting.py` | figures for training curves, confusion matrices, ROC curves and explanations |

## Usage

```
python hierarchical_graph_category_rootcause/train.py --arch encoder              # full
python hierarchical_graph_category_rootcause/train.py --arch encoder --no-fpg     # -FPG
python hierarchical_graph_category_rootcause/train.py --arch encoder --no-sep     # -Sep
python hierarchical_graph_category_rootcause/train.py --arch encoder --no-fpg --no-sep
python hierarchical_graph_category_rootcause/evaluate.py --arch both
```

Results are written to `results/hierarchical_graph_category_rootcause/{arch}_{full,no_fpg,no_sep,no_fpg_no_sep}.json`.
