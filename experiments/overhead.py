"""Instrumentation and inference cost.

For one Hugging Face model the script measures, per repetition:

  baseline step      mean wall time of a training step (forward,
                     backward, optimizer step) without instrumentation
  instrumented step  the same with ``FeatureExtractor`` attached and the
                     attention and hidden-state outputs it reads. The
                     overhead is the extra step time relative to baseline
  peak memory delta  extra peak memory of the instrumented condition over
                     the baseline condition. On GPU, from
                     ``torch.cuda.max_memory_allocated`` with the peak
                     reset before each condition. On CPU, the peak
                     resident set size sampled by a background thread
                     (psutil) during each condition, minus the resident
                     size when the condition starts.
  feature extraction wall time spent inside ``FeatureExtractor`` over the
                     whole instrumented run (every ``step`` call, the
                     ``epoch_end`` calls and ``finalize``), in minutes.
                     ``--epochs`` and ``--steps`` set the length of that
                     run, so it matches the full extraction when they
                     match the fine-tuning run.
  inference          wall time of one diagnosis of the extracted run: the
                     feature vector from ``finalize()`` is ordered by the
                     training data's ``feature_names``, processed with the
                     processing fit on the training rows, and passed
                     through the model's encode, detect, categorize and
                     prototype root-cause steps (``common.predict_fold``).
                     The diagnostic model is trained on DEFault-bench by
                     ``run_defaultpp`` on one grouped fold, whose
                     ``fold_callback`` returns the fold. The mean over
                     ``--infer-reps`` calls is reported.

Each step condition runs ``--warmup`` untimed steps first. The output
records the hardware, the library versions, the batch size, the sequence
length, the number of timed steps and the number of repetitions.

Usage:
    python experiments/overhead.py --model bert-base-uncased --arch encoder
    python experiments/overhead.py --model gpt2 --arch decoder --batch-size 8
"""
from __future__ import annotations

import argparse
import platform
import threading
import time

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from transformers import (AutoModelForCausalLM, AutoModelForSequenceClassification,
                          AutoTokenizer)

from common import apply_processing_in_fold, load_data, predict_fold, run_defaultpp, save
from defaultplusplus import FeatureExtractor


def make_batch(tok, arch, batch_size, seq_len, device):
    text = ["the quick brown fox jumps over the lazy dog " * 8] * batch_size
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    enc = tok(text, max_length=seq_len, truncation=True, padding="max_length",
              return_tensors="pt").to(device)
    enc["labels"] = (torch.zeros(batch_size, dtype=torch.long, device=device)
                     if arch == "encoder" else enc["input_ids"].clone())
    return enc


class PeakMemory:
    """Peak memory of one condition (CUDA allocator or sampled RSS)."""

    def __init__(self, device, interval=0.005):
        self.device, self.interval = device, interval

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.start = torch.cuda.memory_allocated()
        else:
            import psutil
            self.proc = psutil.Process()
            self.start = self.peak = self.proc.memory_info().rss
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()
        return self

    def _sample(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval)

    def __exit__(self, *exc):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            self.peak = torch.cuda.max_memory_allocated()
        else:
            self._stop.set()
            self._thread.join()
            self.peak = max(self.peak, self.proc.memory_info().rss)
        self.delta = self.peak - self.start
        return False


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def run_steps(model, batch, opt, device, steps, warmup, epochs=1, fx=None):
    """Mean timed step (s) and time spent inside the extractor (s)."""
    times, fx_time = [], 0.0
    for epoch in range(epochs):
        for i in range(warmup + steps):
            _sync(device)
            t0 = time.perf_counter()
            out = model(**batch, output_attentions=fx is not None,
                        output_hidden_states=fx is not None)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            if fx is not None:
                t1 = time.perf_counter()
                fx.step(loss=out.loss, outputs=out, input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"], labels=batch["labels"],
                        optimizer=opt, step_time=t1 - t0)
                _sync(device)
                fx_time += time.perf_counter() - t1
            _sync(device)
            if i >= warmup:
                times.append(time.perf_counter() - t0)
        if fx is not None:
            t1 = time.perf_counter()
            fx.epoch_end(epoch)
            fx_time += time.perf_counter() - t1
    return float(np.mean(times)), fx_time


def train_diagnoser(arch):
    """Train DEFault++ on one grouped fold and return that fold."""
    data = load_data(arch)
    tr, te = next(GroupKFold(5).split(data["X"], data["y_detect"], data["groups"]))
    s = run_defaultpp(arch, data=data, outer_splits=lambda d: [(tr, te)],
                      fold_callback=lambda fold: fold)
    return s["fold_callback_results"][0]


def time_inference(fold, feats: dict, arch: str, reps: int) -> float:
    data = fold["data"]
    tr = fold["train_index"]
    x = np.array([[feats.get(n, np.nan) for n in data["feature_names"]]], dtype=np.float32)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _, x_p, *_ = apply_processing_in_fold(data["X"][tr], x, data["feature_names"],
                                              data["y_detect"][tr], arch)
        t1 = time.perf_counter()
        predict_fold(fold, X_te=x_p)
        times.append((time.perf_counter() - t1, t1 - t0))
    return float(np.mean([t[0] for t in times])), float(np.mean([t[1] for t in times]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arch", choices=["encoder", "decoder"], required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--steps", type=int, default=50, help="timed steps per epoch")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--infer-reps", type=int, default=20)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold = train_diagnoser(args.arch)
    tok = AutoTokenizer.from_pretrained(args.model)
    cls = AutoModelForSequenceClassification if args.arch == "encoder" else AutoModelForCausalLM
    rows = []
    for r in range(args.repeats):
        torch.manual_seed(r)
        model = cls.from_pretrained(args.model, attn_implementation="eager").to(device).train()
        if model.config.pad_token_id is None:
            model.config.pad_token_id = tok.pad_token_id or tok.eos_token_id
        batch = make_batch(tok, args.arch, args.batch_size, args.seq_len, device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        with PeakMemory(device) as m_base:
            base_t, _ = run_steps(model, batch, opt, device, args.steps, args.warmup, args.epochs)
        with PeakMemory(device) as m_inst:
            with FeatureExtractor(model, arch=args.arch) as fx:
                inst_t, fx_time = run_steps(model, batch, opt, device, args.steps,
                                            args.warmup, args.epochs, fx)
                t0 = time.perf_counter()
                feats = fx.finalize()
                fx_time += time.perf_counter() - t0
        infer_s, process_s = time_inference(fold, feats, args.arch, args.infer_reps)
        rows.append({"baseline_step_ms": 1000 * base_t, "instrumented_step_ms": 1000 * inst_t,
                     "step_overhead_pct": 100 * (inst_t - base_t) / base_t,
                     "baseline_peak_mem_delta_bytes": int(m_base.delta),
                     "instrumented_peak_mem_delta_bytes": int(m_inst.delta),
                     "peak_mem_overhead_pct": 100 * (m_inst.delta - m_base.delta)
                     / max(m_base.delta, 1),
                     "feature_extraction_min": fx_time / 60.0,
                     "feature_processing_ms": 1000 * process_s,
                     "inference_ms": 1000 * infer_s})
        del model, opt
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    import transformers
    save({"model": args.model, "arch": args.arch, "device": str(device),
          "platform": platform.platform(), "cpu": platform.processor() or platform.machine(),
          "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
          "torch": torch.__version__, "transformers": transformers.__version__,
          "memory_measure": "torch.cuda.max_memory_allocated" if device.type == "cuda"
          else "sampled RSS (psutil)",
          "batch_size": args.batch_size, "seq_len": args.seq_len, "epochs": args.epochs,
          "timed_steps_per_epoch": args.steps, "warmup_steps": args.warmup,
          "repetitions": args.repeats, "inference_repetitions": args.infer_reps,
          "per_repetition": rows, "mean": mean},
         f"overhead_{args.model.replace('/', '_')}.json")


if __name__ == "__main__":
    main()
