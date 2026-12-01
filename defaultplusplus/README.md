# defaultplusplus

The Python package behind DEFault++. The repository
[README](../README.md) describes the
method and how to run the experiments.

## Install

```bash
pip install -e ".[all]"     # from this folder
```

| Extra | Adds |
| --- | --- |
| `hf` | `datasets` and `accelerate`, for the benchmark runner and the Trainer callback |
| `viz` | `matplotlib`, `seaborn` and `rich`, for the evaluation plots |
| `experiments` | `statsmodels`, for the developer-study analysis |
| `dev` | `pytest` and `ruff` |

## Modules

| Module | Contents |
| --- | --- |
| `defaultplusplus.deform` | the 52 DEForm operators, static and dynamic injection, structural verification, the sign-flip kill test, the mutation score and clean variants |
| `defaultplusplus.benchmark` | the benchmark runner behind `defaultpp-benchmark` |
| `defaultplusplus.extraction` | per-step metric collection and its aggregation into per-run features |
| `defaultplusplus.FeatureExtractor`, `defaultplusplus.hf_callback` | feature extraction in a manual training loop or a Hugging Face `Trainer` |
| `defaultplusplus.processing` | feature-group assignment and fold-local feature processing |
| `defaultplusplus.diagnosis` | the diagnostic model |
| `src/data/fundamental_fpg.py` | the Fault Propagation Graph and its group-level adjacency |
| `hierarchical_graph_category_rootcause/` | training and evaluation of the diagnostic model |

## Build DEFault-bench

```bash
defaultpp-benchmark --arch encoder --models bert-base-uncased --tasks sst2,mrpc
```

For every configuration the runner fine-tunes the clean and the mutated model
under five seeds, applies the structural check and the kill
test, and writes killed mutants and retained clean variants to the dataset
CSV. Surviving mutants go to a separate discarded log, with their features
and injected labels. The run summary holds the mutation score and the
clean-versus-clean false-positive rate.

The fine-tuning defaults are as follows. Each one has a command-line flag.

| Setting | Default | Flag |
|---------|---------|------|
| Epochs | 10 | `--epochs` |
| Batch size | 8 | `--batch-size` |
| Learning rate | 5e-5 | `--learning-rate` |
| Warmup ratio | 0.06 | `--warmup-ratio` |
| Maximum sequence length | 64 tokens | `--max-length` |
| Seeds | 42, 123, 456, 789, 101112 | `--seeds` |

The training-phase statistics of each feature split the epochs into
early, middle and late bands, so they need several epochs. With one epoch
the three band means and the final value are equal and the slope has no
trend to measure.

## Tests

```bash
pytest
```

Most tests build small models from configs. A few load small Hugging Face
models, which are downloaded on first use.

## License

Apache-2.0. See [LICENSE](LICENSE).
