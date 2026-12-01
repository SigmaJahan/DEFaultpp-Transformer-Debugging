"""Command-line benchmark driver for DEFault-bench construction.

For every fault configuration the driver verifies the injector, fine-tunes
the clean and the faulty model under the matched seeds and applies the
kill test. Killed mutants become faulty rows. Surviving
mutants go to the discard log. For each base model with ``k`` killed
mutants the driver then keeps ``k`` clean variants as correct rows.
The run summary reports the mutation score of every
operator and the false-positive rate of the kill test on
clean-versus-clean pairs.

Each row holds the features measured on its own runs: the faulty runs for
a faulty row and the variant runs for a correct row.
"""
from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import random
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn

from .._cache_compat import cache_kwarg_name, output_cache
from ..deform import (
    FaultInjector,
    clean_false_positive_rate,
    generate_clean_variants,
    get_injector,
    mutation_score,
    run_one_clean_variant,
    select_clean_variants,
)
from ..deform.fault_config import FaultConfiguration
from ..deform.operators import OPERATORS
from .config_grid import BenchmarkSpec, enumerate_configurations
from .dataset_writer import DatasetWriter, survivor_record
from .runner import run_one_configuration
from .task_metrics import (
    build_compute_metrics, get_task_spec, score_evaluation, supported_tasks,
)


# Kernel operators that need an optimized attention kernel to fall back
# from. Their clean and faulty runs both load the model's default
# optimized backend. Every other configuration runs eager attention,
# where the score tensor that the score faults act on exists.
_OPTIMIZED_BACKEND_OPS = {"KSB", "KFT"}
_OPTIMIZED_BACKEND = "sdpa"
_EAGER = "eager"

# Gradient clipping threshold of the shared fine-tuning setup.
_BASE_MAX_GRAD_NORM = 1.0

# Hugging Face datasets hub sources of the benchmark tasks, as tuples of
# (repository, configuration, text columns or label column, train split,
# evaluation split).
_GLUE_TEXT_COLUMNS = {
    "sst2": ("sentence",),
    "qnli": ("question", "sentence"),
    "rte": ("sentence1", "sentence2"),
    "mrpc": ("sentence1", "sentence2"),
    "qqp": ("question1", "question2"),
}
_LM_SOURCES = {
    "lambada": ("cimec/lambada", None, "text", "train", "validation"),
    "ptb": ("ptb-text-only/ptb_text_only", None, "sentence", "train", "validation"),
    "wikitext2": ("Salesforce/wikitext", "wikitext-2-raw-v1", "text", "train", "validation"),
    # OpenWebText ships a single train split. Evaluation reads its first
    # documents and training reads the documents that follow.
    "openwebtext": ("Skylion007/openwebtext", None, "text", "train", None),
}


class _CallbackAwareTrainer:
    """Factory for a Trainer subclass that feeds the feature callback."""

    @staticmethod
    def build(base_cls, callback):
        class CallbackAwareTrainer(base_cls):
            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):  # type: ignore[override]
                callback.capture_inputs(dict(inputs))
                outputs = model(**inputs)
                callback.capture_outputs(outputs)
                loss = outputs.loss
                return (loss, outputs) if return_outputs else loss

        return CallbackAwareTrainer


class HFFineTuneFn:
    """HuggingFace Trainer fine-tuning function used by the CLI.

    Returns ``(test_metric, features)`` for one run, where ``features``
    are the measurements DEFault++ extracts from that run alone.
    """

    def __init__(self,
                 *,
                 arch: str,
                 epochs: float,
                 batch_size: int,
                 learning_rate: float,
                 warmup_ratio: float,
                 max_train_samples: int | None,
                 max_eval_samples: int | None,
                 max_length: int,
                 work_dir: Path) -> None:
        self.arch = arch
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.warmup_ratio = warmup_ratio
        self.max_train_samples = max_train_samples
        self.max_eval_samples = max_eval_samples
        self.max_length = max_length
        self.work_dir = work_dir
        self.data_seed: int | None = None
        self.attn_implementation = _EAGER

    def __call__(self,
                 model_name: str,
                 task: str,
                 seed: int,
                 injector: FaultInjector | Any | None,
                 ) -> tuple[float, dict[str, float]]:
        _seed_everything(seed)
        try:
            return self._run(model_name, task, seed, injector)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _run(self, model_name: str, task: str, seed: int,
             injector: FaultInjector | Any | None) -> tuple[float, dict[str, float]]:
        from transformers import AutoTokenizer, Trainer
        from defaultplusplus.hf_callback import DEFaultPlusCallback

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.arch == "encoder":
            from transformers import AutoModelForSequenceClassification
            train_ds, eval_ds, num_labels = load_encoder_dataset(
                task, tokenizer, self.max_train_samples, self.max_eval_samples,
                self.max_length)
            model = _from_pretrained(AutoModelForSequenceClassification, model_name,
                                     self.attn_implementation, num_labels=num_labels)
        else:
            from transformers import AutoModelForCausalLM
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            train_ds, eval_ds = load_decoder_dataset(
                task, tokenizer, self.max_train_samples, self.max_eval_samples,
                self.max_length)
            model = _from_pretrained(AutoModelForCausalLM, model_name,
                                     self.attn_implementation)
            if getattr(model.config, "pad_token_id", None) is None:
                model.config.pad_token_id = tokenizer.pad_token_id

        bound = _materialize_injector(injector, model)
        max_grad_norm = _BASE_MAX_GRAD_NORM
        replacement = getattr(bound, "operator_id", None) == "RGC"
        if replacement:
            # RGC replaces the Trainer's own clipping threshold, so the
            # Trainer clips once at the replacement value.
            bound.trainer_managed = True  # type: ignore[union-attr]
            max_grad_norm = float(bound.param_value)  # type: ignore[union-attr]
            if max_grad_norm == _BASE_MAX_GRAD_NORM:
                raise ValueError("RGC threshold equals the base clipping threshold")

        callback = DEFaultPlusCallback(arch=self.arch)
        trainer_cls = _CallbackAwareTrainer.build(Trainer, callback)
        args = _training_args(
            output_dir=self.work_dir / f"seed_{seed}_{random.randrange(10**9)}",
            epochs=self.epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            warmup_ratio=self.warmup_ratio,
            seed=seed,
            data_seed=self.data_seed,
            max_grad_norm=max_grad_norm,
        )
        kwargs: dict[str, Any] = {
            "model": model,
            "args": args,
            "train_dataset": train_ds,
            "eval_dataset": eval_ds,
            "callbacks": [callback],
        }
        if self.arch == "encoder":
            kwargs["compute_metrics"] = build_compute_metrics(task)
        tok_kwarg = ("processing_class"
                     if "processing_class" in inspect.signature(Trainer.__init__).parameters
                     else "tokenizer")
        kwargs[tok_kwarg] = tokenizer
        trainer = trainer_cls(**kwargs)

        with (bound if bound is not None else nullcontext()):
            trainer.train()
            metrics = trainer.evaluate()
            if self.arch == "decoder":
                # Log-perplexity by cached autoregressive decoding, so a
                # KV-cache fault reaches the task metric.
                metrics = {"eval_loss": cached_log_perplexity(model, eval_ds, self.batch_size)}

        features = callback.feature_vector
        if features is None and callback.extractor is not None:
            features = callback.extractor.finalize()
        features = dict(features or {})
        try:
            metric = score_evaluation(task, metrics)
        except KeyError as exc:
            raise RuntimeError(
                f"task {task!r} aggregator could not score evaluate() output: "
                f"{exc}. Eval keys: {sorted(metrics)}"
            ) from exc
        return metric, features


@torch.no_grad()
def cached_log_perplexity(model: nn.Module, dataset: Any, batch_size: int) -> float:
    """Mean per-token negative log-likelihood under cached decoding.

    Each sequence is decoded one token at a time. Step ``t`` feeds token
    ``t`` with the KV cache of tokens ``0..t-1`` and scores token ``t+1``.
    Padding positions are not scored.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    cache_kw = cache_kwarg_name(model)
    total_nll, total_tokens = 0.0, 0
    try:
        for start in range(0, len(dataset), batch_size):
            rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            ids = torch.stack([r["input_ids"] for r in rows]).to(device)
            mask = torch.stack([r["attention_mask"] for r in rows]).to(device)
            cache = None
            for t in range(ids.shape[1] - 1):
                if int(mask[:, t + 1].sum()) == 0:
                    break
                step_kwargs: dict[str, Any] = {
                    "input_ids": ids[:, t:t + 1],
                    "attention_mask": mask[:, :t + 1],
                    "use_cache": True,
                }
                if cache is not None:
                    step_kwargs[cache_kw] = cache
                out = model(**step_kwargs)
                cache = output_cache(out)
                logp = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)
                target = ids[:, t + 1]
                keep = mask[:, t + 1].bool()
                nll = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
                total_nll += float(nll[keep].sum())
                total_tokens += int(keep.sum())
    finally:
        model.train(was_training)
    if total_tokens == 0:
        raise RuntimeError("the evaluation set has no scored token")
    return total_nll / total_tokens


def default_feature_builder(clean: list[dict[str, float]],
                            faulty: list[dict[str, float]]) -> dict[str, float]:
    """Return the features of the faulty runs, averaged over seeds.

    The row of a configuration holds the absolute features measured on
    its own runs. For a clean variant the second argument holds the
    variant runs. Called with the clean runs as the second argument, it
    gives the matched reference features.

    A feature that a seed could not measure is NaN for that seed, and a
    key absent from a seed counts as NaN. The average skips NaN seeds and
    is NaN when no seed measured the feature.
    """
    keys = sorted(set().union(*(d.keys() for d in faulty))) if faulty else []
    return {key: _mean([d.get(key, math.nan) for d in faulty]) for key in keys}


_CLEAN_HYPERPARAMS = ("learning_rate", "batch_size", "epochs", "warmup_ratio", "data_seed")


def make_clean_fine_tune(base_fine_tune: HFFineTuneFn):
    """Adapt an :class:`HFFineTuneFn` to the clean-variant call signature.

    The correct path calls ``fine_tune(model, task, seed, hyperparams)``
    with no injector. The adapter applies ``learning_rate``,
    ``batch_size``, ``epochs``, ``warmup_ratio`` and ``data_seed`` to a
    copy of the base fine-tune function. Any other key is an error.
    """
    def _clean_fine_tune(model: str, task: str, seed: int,
                         hyperparams: dict[str, Any]) -> tuple[float, dict]:
        unknown = set(hyperparams) - set(_CLEAN_HYPERPARAMS)
        if unknown:
            raise ValueError(f"unsupported clean-variant hyperparameters: {sorted(unknown)}")
        fn = copy.copy(base_fine_tune)
        fn.attn_implementation = _EAGER
        for key, value in hyperparams.items():
            setattr(fn, key, value)
        return fn(model, task, seed, None)

    return _clean_fine_tune


class _CleanRunCache:
    """Memoize clean runs, which every configuration of a base model shares.

    A clean run is fully determined by the model, task, seed, attention
    backend and hyperparameters, so repeated requests reuse the first
    result.
    """

    def __init__(self, fine_tune: HFFineTuneFn) -> None:
        self.fine_tune = fine_tune
        self.clean = make_clean_fine_tune(fine_tune)
        self._store: dict[tuple, tuple[float, dict]] = {}

    def _base_hp(self) -> dict[str, Any]:
        f = self.fine_tune
        return {"learning_rate": f.learning_rate, "batch_size": f.batch_size,
                "epochs": f.epochs, "warmup_ratio": f.warmup_ratio}

    def faulty_path(self, model: str, task: str, seed: int, injector: Any):
        if injector is not None:
            return self.fine_tune(model, task, seed, injector)
        key = (model, task, seed, self.fine_tune.attn_implementation,
               tuple(sorted(self._base_hp().items())))
        if key not in self._store:
            self._store[key] = self.fine_tune(model, task, seed, None)
        return self._store[key]

    def clean_path(self, model: str, task: str, seed: int, hyperparams: dict[str, Any]):
        hp = {**self._base_hp(), **hyperparams}
        key = (model, task, seed, _EAGER, tuple(sorted(hp.items())))
        if key not in self._store:
            self._store[key] = self.clean(model, task, seed, hyperparams)
        return self._store[key]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", required=True, choices=("encoder", "decoder"))
    parser.add_argument("--models", required=True, help="Comma-separated HF model names.")
    parser.add_argument(
        "--tasks", required=True,
        help=("Comma-separated benchmark task names. Supported: "
              + ", ".join(supported_tasks())),
    )
    parser.add_argument("--operators", default="", help="Comma-separated operator IDs. Empty means all.")
    parser.add_argument("--severities", default="low,medium,high")
    parser.add_argument("--seeds", default="42,123,456,789,101112")
    parser.add_argument("--layers", default="",
                        help=("Comma-separated layers on the 1..L scale for one mutant. "
                              "Empty means every block."))
    parser.add_argument("--output", default="",
                        help="CSV path. Default: data/{arch}_dataset.csv")
    parser.add_argument("--status-dir", default="",
                        help="Optional directory for per-config status JSON files.")
    parser.add_argument("--epochs", type=float, default=10.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="Limit on training examples. Default: the full train split.")
    parser.add_argument("--max-eval-samples", type=int, default=None,
                        help="Limit on evaluation examples. Default: the full validation split.")
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--no-clean-variants", action="store_true",
                        help="Skip the correct class (k clean variants per base model).")
    parser.add_argument("--clean-candidate-factor", type=int, default=3,
                        help=("Test at most factor * k clean-variant candidates per base "
                              "model while looking for k retained variants."))
    parser.add_argument("--fpr-pairs", type=int, default=1,
                        help=("Clean-versus-clean pairs per base model that differ only in "
                              "random seed, for the false-positive rate of the kill test."))
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    seeds = _parse_ints(args.seeds)
    if not seeds:
        raise SystemExit("--seeds must contain at least one integer")

    operators = _parse_csv(args.operators)
    _validate_operators(operators)
    tasks = _parse_csv(args.tasks)
    _validate_tasks(tasks, arch=args.arch)
    models = _parse_csv(args.models)
    output = Path(args.output) if args.output else Path("data") / f"{args.arch}_dataset.csv"

    spec = BenchmarkSpec(
        arch=args.arch,
        models=models,
        tasks=tasks,
        operators=operators,
        layer_sets=(_parse_ints(args.layers),),
        severities=_parse_csv(args.severities),
        seeds=(seeds[0],),
    )

    work_dir = Path(tempfile.mkdtemp(prefix="defaultpp_benchmark_"))
    fine_tune = HFFineTuneFn(
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        max_length=args.max_length,
        work_dir=work_dir,
    )
    runs = _CleanRunCache(fine_tune)
    verifier_factory = _build_verifier_factory(args.arch, fine_tune)

    killed_outcomes: list[Any] = []
    survivors: list[Any] = []
    discarded: list[Any] = []
    for config in enumerate_configurations(spec):
        fine_tune.attn_implementation = (_OPTIMIZED_BACKEND
                                         if config.operator_id in _OPTIMIZED_BACKEND_OPS
                                         else _EAGER)
        task_spec = get_task_spec(config.task)
        outcome = run_one_configuration(
            config=config,
            injector_factory=_lazy_injector_factory,
            fine_tune=runs.faulty_path,
            feature_builder=default_feature_builder,
            higher_is_better=task_spec.higher_is_better,
            alpha=args.alpha,
            verifier_factory=verifier_factory,
            seeds=seeds,
            output_dir=Path(args.status_dir) if args.status_dir else None,
        )
        if not outcome.ok:
            discarded.append(outcome)
            print(f"[defaultpp-benchmark] DISCARDED {config.config_id()} "
                  f"({outcome.status.value}): {outcome.discard_reason}")
            continue
        assert outcome.mutant is not None  # narrowed by status==ok
        if outcome.mutant.killed:
            killed_outcomes.append(outcome)
        else:
            survivors.append(outcome)
        print(f"[defaultpp-benchmark] {config.config_id()} "
              f"killed={outcome.mutant.killed} p={outcome.mutant.p_value:.5g}")
    fine_tune.attn_implementation = _EAGER

    # ── Correct class and clean-versus-clean pairs ───────────────────
    base_hp = {"learning_rate": args.learning_rate, "batch_size": args.batch_size,
               "epochs": args.epochs, "warmup_ratio": args.warmup_ratio}
    correct_samples: list[Any] = []
    rejected_candidates: list[Any] = []
    candidate_outcomes: list[bool] = []
    strata: list[dict] = []
    fpr_pairs: list[tuple[tuple[float, ...], tuple[float, ...]]] = []
    fpr_directions: list[bool] = []
    for model_name in models:
        for task in tasks:
            task_spec = get_task_spec(task)
            k = sum(1 for o in killed_outcomes
                    if o.mutant.config.model == model_name and o.mutant.config.task == task)

            # Seed-only clean pairs, evaluated before any variant is selected.
            for variant in generate_clean_variants(
                    model_name, task, args.fpr_pairs, base_seed=seeds[0],
                    vary_hyperparams=False, vary_data_order=False, start_index=100_000):
                pair = run_one_clean_variant(
                    variant, runs.clean_path, default_feature_builder,
                    higher_is_better=task_spec.higher_is_better, alpha=args.alpha,
                    seeds=seeds, base_hyperparams=base_hp)
                if pair.base_metrics and pair.variant_metrics:
                    fpr_pairs.append((pair.base_metrics, pair.variant_metrics))
                    fpr_directions.append(task_spec.higher_is_better)

            retained: list[Any] = []
            candidates: list[Any] = []
            if not args.no_clean_variants and k > 0:
                retained, candidates = select_clean_variants(
                    model_name, task, k, runs.clean_path, default_feature_builder,
                    higher_is_better=task_spec.higher_is_better, alpha=args.alpha,
                    seeds=seeds, base_hyperparams=base_hp,
                    max_candidates=args.clean_candidate_factor * k)
            correct_samples.extend(retained)
            rejected_candidates.extend(c for c in candidates if not c.retained)
            candidate_outcomes.extend(c.killed for c in candidates if c.p_value is not None)
            strata.append({"model": model_name, "task": task, "killed_mutants": k,
                           "clean_variants_kept": len(retained),
                           "clean_candidates_tested": len(candidates)})
            for sample in candidates:
                label = "CORRECT" if sample.retained else "DISCARDED"
                print(f"[defaultpp-benchmark] {label} {sample.variant.config_id()} "
                      f"(clean): p={sample.p_value}")

    # ── Dataset rows ─────────────────────────────────────────────────
    if killed_outcomes or correct_samples:
        key_sets = [o.mutant.feature_vector.keys() for o in killed_outcomes]
        key_sets += [s.feature_vector.keys() for s in correct_samples if s.feature_vector]
        feature_columns = sorted(set().union(*key_sets)) if key_sets else []
        writer = DatasetWriter(output, fixed_columns=feature_columns,
                               arch=args.arch, seeds=seeds)
        for outcome in killed_outcomes:
            writer.append(outcome.mutant)
        for sample in correct_samples:
            writer.append_correct_sample(sample)

    discard_log = output.with_name(f"{output.stem}.discarded.jsonl")
    if discarded or survivors or rejected_candidates:
        _write_discard_log(discard_log, discarded,
                           extra=[survivor_record(o.mutant) for o in survivors]
                           + [_rejected_clean_record(s) for s in rejected_candidates])
        print(f"[defaultpp-benchmark] wrote discard log to {discard_log}")

    # ── Run summary ──────────────────────────────────────────────────
    completed = killed_outcomes + survivors
    summary = {
        "arch": args.arch,
        "alpha": args.alpha,
        "seeds": list(seeds),
        "configurations": {
            "killed": len(killed_outcomes),
            "survived": len(survivors),
            "discarded": len(discarded),
        },
        "mutation_score": mutation_score(
            (o.mutant.config.operator_id, o.mutant.killed) for o in completed),
        "clean_false_positive_rate": clean_false_positive_rate(
            fpr_pairs, fpr_directions, alpha=args.alpha),
        "clean_variant_candidates": {
            "tested": len(candidate_outcomes),
            "flagged": sum(candidate_outcomes),
            "flag_rate": (sum(candidate_outcomes) / len(candidate_outcomes)
                          if candidate_outcomes else None),
        },
        "strata": strata,
        "rows": {"faulty": len(killed_outcomes), "correct": len(correct_samples)},
    }
    summary_path = output.with_name(f"{output.stem}.summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, default=str))

    print(f"[defaultpp-benchmark] wrote {len(killed_outcomes) + len(correct_samples)} row(s) "
          f"to {output} ({len(killed_outcomes)} faulty, {len(correct_samples)} correct); "
          f"{len(survivors)} surviving and {len(discarded)} discarded configuration(s); "
          f"summary in {summary_path}")
    if discarded:
        _print_discard_summary(discarded)
    return 0


def _build_verifier_factory(arch: str, fine_tune: HFFineTuneFn):
    """Return a verifier_factory closure for the runner.

    On every call it loads a throwaway copy of the model with the
    attention backend of the current configuration, constructs the
    injector, and dispatches to the matching :class:`StructuralVerifier`
    check. Static faults are checked against the parameter set and the
    relative magnitude that the severity implies. Forward-wrapping faults
    are checked against the modules they claim to wrap.
    """
    from ..deform import get_expected_modules, get_expected_parameter_names
    from ..deform.injection import StaticFault
    from ..deform.validation import StructuralVerifier, VerificationResult

    verifier = StructuralVerifier()

    def _factory(config):
        try:
            model = _construct_throwaway_model(arch, config.model, fine_tune.attn_implementation)
        except Exception as exc:
            return VerificationResult(
                ok=False,
                message=(f"could not load throwaway model {config.model!r} "
                         f"for verification: {type(exc).__name__}: {exc}"),
            )
        try:
            injector = _lazy_injector_factory(config)(model)
        except Exception as exc:
            return VerificationResult(
                ok=False,
                message=f"injector construction failed: {type(exc).__name__}: {exc}",
            )
        try:
            if isinstance(injector, StaticFault):
                expected = get_expected_parameter_names(model, injector)
                return verifier.verify_static(
                    model, injector, expected,
                    expected_severity=getattr(injector, "expected_relative_change", None))
            modules = get_expected_modules(model, injector)
            if modules:
                return verifier.verify_dynamic(model, injector, modules)
            # Attribute-style faults exercise their own context manager
            # round trip. Success is an enter/exit cycle without error.
            with injector:
                pass
            return VerificationResult(ok=True)
        except Exception as exc:
            return VerificationResult(
                ok=False,
                message=f"verifier raised {type(exc).__name__}: {exc}",
            )

    return _factory


def _construct_throwaway_model(arch: str, model_name: str, attn_implementation: str) -> nn.Module:
    if arch == "encoder":
        from transformers import AutoModelForSequenceClassification
        return _from_pretrained(AutoModelForSequenceClassification, model_name,
                                attn_implementation, num_labels=2)
    from transformers import AutoModelForCausalLM
    return _from_pretrained(AutoModelForCausalLM, model_name, attn_implementation)


def _rejected_clean_record(sample: Any) -> dict:
    return {
        "config_id": sample.variant.config_id(),
        "model": sample.variant.model,
        "task": sample.variant.task,
        "status": "clean_variant_rejected",
        "reason": sample.rejected_reason,
        "p_value": sample.p_value,
    }


def _write_discard_log(path: Path, discarded: list, extra: list[dict] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for outcome in discarded:
            f.write(json.dumps(outcome.discard_record(), default=str) + "\n")
        for record in extra or []:
            f.write(json.dumps(record, default=str) + "\n")


def _print_discard_summary(discarded: list) -> None:
    counts: dict[str, int] = {}
    for outcome in discarded:
        counts[outcome.status.value] = counts.get(outcome.status.value, 0) + 1
    parts = ", ".join(f"{status}={n}" for status, n in sorted(counts.items()))
    print(f"[defaultpp-benchmark] discard summary: {parts}")


def _lazy_injector_factory(config: FaultConfiguration):
    injector_cls = get_injector(
        config.operator_id,
        layers=config.layers,
        param_value=config.param_value,
        severity=config.severity,
    )

    def bind(model: nn.Module) -> FaultInjector:
        return injector_cls(model)

    return bind


def _materialize_injector(injector: Any, model: nn.Module) -> FaultInjector | None:
    if injector is None:
        return None
    if isinstance(injector, FaultInjector):
        return injector
    if callable(injector):
        bound = injector(model)
        if not isinstance(bound, FaultInjector):
            raise TypeError("injector factory must return a FaultInjector")
        return bound
    raise TypeError("injector must be a FaultInjector or callable")


def _training_args(**kwargs):
    from transformers import TrainingArguments

    params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    return TrainingArguments(
        output_dir=str(kwargs["output_dir"]),
        num_train_epochs=kwargs["epochs"],
        per_device_train_batch_size=kwargs["batch_size"],
        per_device_eval_batch_size=kwargs["batch_size"],
        learning_rate=kwargs["learning_rate"],
        warmup_ratio=kwargs["warmup_ratio"],
        lr_scheduler_type="linear",
        fp16=torch.cuda.is_available(),
        weight_decay=0.0,
        max_grad_norm=kwargs["max_grad_norm"],
        seed=kwargs["seed"],
        data_seed=kwargs["data_seed"],
        # The datasets hold exactly the model inputs, and a fault that wraps
        # ``model.forward`` hides the argument names the Trainer would use
        # to select columns.
        remove_unused_columns=False,
        save_strategy="no",
        logging_strategy="no",
        report_to=[],
        disable_tqdm=True,
        **{eval_key: "epoch"},
    )


def _from_pretrained(model_cls: Any, model_name: str, attn_implementation: str, **kwargs: Any):
    return model_cls.from_pretrained(model_name, attn_implementation=attn_implementation,
                                     **kwargs)


def _dataset_error(task: str, source: str, exc: Exception) -> RuntimeError:
    return RuntimeError(
        f"could not load task {task!r} from the Hugging Face datasets hub ({source}): "
        f"{type(exc).__name__}: {exc}")


def load_encoder_dataset(task: str, tokenizer: Any, max_train: int | None, max_eval: int | None,
                         max_length: int):
    """Load a GLUE task with its standard train and validation splits."""
    if task not in _GLUE_TEXT_COLUMNS:
        raise ValueError(f"no GLUE loader for encoder task {task!r}")
    try:
        from datasets import load_dataset
        raw = load_dataset("glue", task)
    except Exception as exc:
        raise _dataset_error(task, f"glue/{task}", exc) from exc
    cols = _GLUE_TEXT_COLUMNS[task]

    def tokenize(batch):
        texts = [batch[c] for c in cols]
        return tokenizer(*texts, padding="max_length", truncation=True, max_length=max_length)

    def prepare(split, n):
        ds = raw[split]
        if n is not None:
            ds = ds.select(range(min(n, len(ds))))
        ds = ds.map(tokenize, batched=True).rename_column("label", "labels")
        return ds.with_format("torch", columns=["input_ids", "attention_mask", "labels"])

    return prepare("train", max_train), prepare("validation", max_eval), 2


def load_decoder_dataset(task: str, tokenizer: Any, max_train: int | None, max_eval: int | None,
                         max_length: int):
    """Load a language-modeling corpus with its standard splits."""
    if task not in _LM_SOURCES:
        raise ValueError(f"no loader for decoder task {task!r}")
    repo, config, column, train_split, eval_split = _LM_SOURCES[task]
    source = repo + (f"/{config}" if config else "")
    try:
        from datasets import load_dataset
        if eval_split is None:
            # The corpus has one split, so the first documents form the
            # evaluation set and the following ones the training set.
            if max_train is None or max_eval is None:
                raise ValueError(f"task {task!r} has only a train split. Pass "
                                 "--max-train-samples and --max-eval-samples.")
            stream = load_dataset(repo, config, split=train_split, streaming=True)
            texts = _take_texts(stream, column, max_eval + max_train)
            eval_text, train_text = texts[:max_eval], texts[max_eval:]
        else:
            raw = load_dataset(repo, config)
            train_text = _take_texts(raw[train_split], column, max_train)
            eval_text = _take_texts(raw[eval_split], column, max_eval)
    except Exception as exc:
        raise _dataset_error(task, source, exc) from exc
    if ((max_train is not None and len(train_text) < max_train)
            or (max_eval is not None and len(eval_text) < max_eval)):
        raise RuntimeError(f"task {task!r} ({source}) has fewer non-empty texts than requested")
    return (_causal_lm_dataset(tokenizer, train_text, max_length),
            _causal_lm_dataset(tokenizer, eval_text, max_length))


def _take_texts(rows: Any, column: str, n: int | None) -> list[str]:
    out: list[str] = []
    for row in rows:
        text = row[column]
        if isinstance(text, str) and text.strip():
            out.append(text)
            if n is not None and len(out) >= n:
                break
    return out


def _causal_lm_dataset(tokenizer: Any, texts: list[str], max_length: int):
    enc = tokenizer(texts, padding="max_length", truncation=True,
                    max_length=max_length, return_tensors="pt")
    labels = enc["input_ids"].clone()
    labels[enc["attention_mask"] == 0] = -100  # padding is not scored
    enc["labels"] = labels
    return _TorchDictDataset(dict(enc))


class _TorchDictDataset(torch.utils.data.Dataset):
    def __init__(self, columns: dict[str, torch.Tensor]) -> None:
        self.columns = columns
        self.length = len(next(iter(columns.values()))) if columns else 0

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {key: value[idx] for key, value in self.columns.items()}


def _parse_csv(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def _validate_operators(operators: tuple[str, ...]) -> None:
    unknown = [op for op in operators if op not in OPERATORS]
    if unknown:
        raise SystemExit(f"Unknown operator IDs: {', '.join(unknown)}")


def _validate_tasks(tasks: tuple[str, ...], *, arch: str) -> None:
    """Reject unsupported task ids and arch/task mismatches up front.

    Every ``--tasks`` entry must appear in ``TASK_METRICS`` and its
    registered ``arch`` must match ``--arch``.
    """
    if not tasks:
        raise SystemExit("--tasks must list at least one task id")
    unknown = []
    arch_mismatch = []
    for task in tasks:
        try:
            spec = get_task_spec(task)
        except KeyError:
            unknown.append(task)
            continue
        if spec.arch != arch:
            arch_mismatch.append((task, spec.arch))
    if unknown:
        raise SystemExit(
            f"Unknown task(s): {', '.join(unknown)}. "
            f"Supported tasks: {', '.join(supported_tasks())}"
        )
    if arch_mismatch:
        details = ", ".join(f"{t}(arch={a})" for t, a in arch_mismatch)
        raise SystemExit(
            f"--arch={arch!r} is incompatible with task(s) {details}. "
            f"Supported {arch} tasks: {', '.join(supported_tasks(arch))}"
        )


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mean(values: Iterable[Any]) -> float:
    """Mean over seeds that skips NaN. NaN when no seed has a number.

    A value that is not a number counts as NaN. Infinite values are kept,
    so an infinite measurement stays visible in the average.
    """
    nums = []
    for value in values:
        try:
            nums.append(float(value))
        except (TypeError, ValueError):
            nums.append(math.nan)
    measured = [v for v in nums if not math.isnan(v)]
    return sum(measured) / len(measured) if measured else math.nan

if __name__ == "__main__":
    raise SystemExit(main())
