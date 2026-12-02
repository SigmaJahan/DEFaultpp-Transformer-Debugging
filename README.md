# DEFault++

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2604.28118-b31b1b.svg)](https://arxiv.org/abs/2604.28118)

Replication package for the paper **Hierarchical Fault Detection and Diagnosis
for Transformer Architectures** by Sigma Jahan, Saurabhsingh Rajput, Tushar
Sharma and Mohammad Masudur Rahman. The paper is under review at ACM
Transactions on Software Engineering and Methodology (TOSEM). The preprint is
[arXiv:2604.28118](https://arxiv.org/abs/2604.28118).

DEFault++ detects and diagnoses faults in transformer programs. It reads the
component-level measurements of one fine-tuning run and answers three
questions in order.

1. **Fault detection (Level 1).** Is the run faulty?
2. **Fault categorization (Level 2).** Which transformer component is
   responsible (QKV, masking, LayerNorm, KV cache, and so on)?
3. **Root-cause diagnosis (Level 3).** Which root cause fits the evidence,
   and which feature groups support that diagnosis?

<p align="center">
  <img src="docs/figures/fig_technique_overview.png" width="90%"
       alt="DEFault++ takes runtime measurements from a transformer program, encodes them by feature group, passes messages over the Fault Propagation Graph, then runs fault detection, fault categorization and prototype-based root-cause diagnosis.">
</p>

## Headline results

- DEFault-bench holds 5,556 labeled runs from mutation testing across seven
  models, nine tasks, and both encoder and decoder architectures.
- DEFault++ improves fault detection over four prior techniques, with an F1
  between 0.826 and 0.909.
- In a developer study with 21 participants, DEFault++ raised repair accuracy
  from 57.1% to 83.3%.

All numbers above are the values reported in the paper.

## Repository layout

| Folder | Contents |
| --- | --- |
| [`defaultplusplus/src/defaultplusplus/deform/`](defaultplusplus/src/defaultplusplus/deform/) | DEForm, the 52 mutation operators, fault injection and mutant validation |
| [`defaultplusplus/src/defaultplusplus/benchmark/`](defaultplusplus/src/defaultplusplus/benchmark/) | DEFault-bench construction (`defaultpp-benchmark`) |
| [`defaultplusplus/src/defaultplusplus/extraction/`](defaultplusplus/src/defaultplusplus/extraction/) | feature extraction during fine-tuning |
| [`defaultplusplus/src/data/fundamental_fpg.py`](defaultplusplus/src/data/fundamental_fpg.py) | the Fault Propagation Graph |
| [`defaultplusplus/src/defaultplusplus/diagnosis/`](defaultplusplus/src/defaultplusplus/diagnosis/) | the diagnostic model |
| [`defaultplusplus/hierarchical_graph_category_rootcause/`](defaultplusplus/hierarchical_graph_category_rootcause/README.md) | training with nested grouped cross-validation, and the ablations |
| [`experiments/`](experiments/README.md) | one script per additional evaluation |
| [`realworld_evaluation/`](realworld_evaluation/REPRODUCTION_SCOPE.md) | reproductions of the eleven real-world faults |
| [`developer_study/`](developer_study/README.md) | de-identified developer-study responses and answer key |

---

## Install

```bash
pip install -e "./defaultplusplus[all]"
```

The package needs Python 3.10 or later. Feature extraction supports encoder
models (BERT, RoBERTa, ELECTRA, DistilBERT) and decoder models (GPT-2,
GPT-Neo, Llama, Mistral, Qwen2).

## Build DEFault-bench

```bash
defaultpp-benchmark --arch encoder --models bert-base-uncased,roberta-base \
    --tasks sst2,qnli,rte,mrpc,qqp
```

The runner fine-tunes for 10 epochs by default. The other options and
their defaults are listed in
[`defaultplusplus/README.md`](defaultplusplus/README.md).

For every configuration the runner fine-tunes the clean and the mutated
model under five matched seeds, checks that the fault was
applied, runs the kill test, and writes one row per killed mutant and per
retained clean variant to `data/{arch}_dataset.csv`. Each row holds the
features of its own runs averaged over the seeds. Surviving mutants go to a
separate discard log. The training and evaluation scripts read these CSVs
from `data/`, or from the folder in `DEFAULTPP_DATA`.

## Run the evaluation

```bash
cd defaultplusplus
python hierarchical_graph_category_rootcause/train.py --arch encoder
python hierarchical_graph_category_rootcause/evaluate.py --arch encoder
```

`train.py` runs the nested grouped cross-validation.
`evaluate.py` runs the full model and the -FPG, -Sep and -FPG-Sep variants.
[`experiments/README.md`](experiments/README.md) describes the other
evaluation scripts.

## Extract features from a new run

```python
from defaultplusplus import FeatureExtractor

with FeatureExtractor(model, arch="encoder") as fx:
    for epoch in range(num_epochs):
        for batch in loader:
            outputs = model(**batch, output_attentions=True, output_hidden_states=True)
            outputs.loss.backward()
            optimizer.step()
            fx.step(loss=outputs.loss, outputs=outputs,
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"], optimizer=optimizer)
            optimizer.zero_grad()
        fx.epoch_end(epoch)
        fx.record_validation(epoch, eval_loop(model))
    features = fx.finalize()   # the feature vector of this run
```

With the Hugging Face `Trainer`, use `DEFaultPlusTrainer` with
`DEFaultPlusCallback` from `defaultplusplus.hf_callback`.

---

## Method

### Fault taxonomy and DEForm

DEFault++ covers 12 fault categories and 45 root causes. KV Cache applies
only to decoders, so encoders use 11 categories and 40 root causes. DEForm
injects faults with 52 mutation operators, each mapped to one root cause.
The operator catalog is in
[`deform/operators.py`](defaultplusplus/src/defaultplusplus/deform/operators.py).

<p align="center">
  <img src="docs/figures/fig_fault_taxonomy.png" width="95%"
       alt="Taxonomy of transformer faults with five architecture-level categories and seven attention-specific categories, each expanded into its root causes.">
</p>

### DEFault-bench

Each mutant is fine-tuned against its clean model under five matched seeds.
A one-sided exact sign-flip test decides whether the mutant changes task
performance. Killed mutants form the faulty class, and
label-preserving clean variants form the correct class.

<p align="center">
  <img src="docs/figures/fig_benchmark_construction.png" width="80%"
       alt="Benchmark construction. A clean model and a mutated model are fine-tuned, features are collected during training, and mutant validation decides which mutants are kept as faulty instances.">
</p>

### Fault Propagation Graph

The FPG connects transformer components along the paths through which a
change propagates. Message passing uses the forward propagation
relations M1, M2, M3 and M7 as edges. Cross-layer propagation (M4) repeats
M1 and M3 across layers. Backward propagation (M5) enters through the
gradient features, and architecture-wide intervention (M6) enters through
the fault labels.

<p align="center">
  <img src="docs/figures/fig_adjacency_matrix.png" width="55%"
       alt="Group-level adjacency matrix of the decoder diagnostic model, with FPG edges between structural feature groups and self-loops for the non-structural groups.">
</p>

### Features and model

DEFault++ records layer-internal, gradient, behavioral and validation
metrics during fine-tuning. It aggregates them by layer, epoch and training
phase into 1,600 encoder or 1,705 decoder features. Each
feature group has its own encoder, the group embeddings exchange messages
over the FPG, and three heads produce the diagnosis. Level 3 is the nearest
root-cause prototype within the predicted category. The per-group distance
margins give the supporting feature groups.

<p align="center">
  <img src="docs/figures/fig_feature_construction.png" width="85%"
       alt="Feature construction. Metrics collected during training are aggregated by layer, epoch and training phase into one fixed-length feature vector.">
</p>

---

## Citation

```bibtex
@article{jahan2026defaultpp,
  title   = {Hierarchical Fault Detection and Diagnosis for Transformer Architectures},
  author  = {Jahan, Sigma and Rajput, Saurabhsingh and Sharma, Tushar and Rahman, Mohammad Masudur},
  journal = {arXiv preprint arXiv:2604.28118},
  year    = {2026},
  note    = {Under review at ACM Transactions on Software Engineering and Methodology}
}
```

The same metadata is in [`CITATION.cff`](CITATION.cff).

## License

Apache-2.0. See [`LICENSE`](LICENSE).
