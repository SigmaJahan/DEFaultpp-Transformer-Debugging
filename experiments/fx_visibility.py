"""Which DEForm faults a static model graph can see.

For each operator we trace the clean model and the mutated model with
the Hugging Face ``torch.fx`` symbolic tracer (``transformers.utils.fx``)
under the same settings, and call a fault *graph-visible* when the two
graphs differ in their operations, their connections, or the tensor
shapes recorded by shape propagation on one fixed input. Parameter values
and cache contents are not part of the comparison. This is a graph-only
test, not a claim about every static analysis.

``transformers.utils.fx`` exists in transformers 4.x and was removed in
transformers 5, so the script requires transformers < 5 and stops with an
error otherwise. It records the torch and transformers versions with the
results.

Decoder models are traced with the KV cache enabled: the probe is split
into a prefix and one new token, the prefix's cache is passed as
``past_key_values``, and the model runs with ``use_cache=True``, so
operators that act on the cache can change the traced graph.

Operators are split by mechanism (``deform/operator_impls``):
  parameter_value  the injector changes stored parameter values (static
                   faults) or only the parameter updates (gradient hooks,
                   frozen gradients), and leaves the forward path unchanged
  forward_path     the injector changes the forward computation (wrapped
                   forward methods, attention settings, masks, positions,
                   kernels, cache handling, module attributes)
Operators that cannot be traced are reported as ``untraceable``.

Usage:
    python experiments/fx_visibility.py --model distilbert-base-uncased --arch encoder
    python experiments/fx_visibility.py --model gpt2 --arch decoder
"""
from __future__ import annotations

import argparse

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from common import save
from defaultplusplus.deform import OPERATORS, get_injector
from defaultplusplus.deform.injection import StaticFault
from defaultplusplus.deform.operator_impls.registry import _RequiresGradFault
from defaultplusplus.deform.operator_impls.runtime_faults import GradientHookFault

try:
    from transformers.utils.fx import symbolic_trace
except ImportError as exc:  # transformers >= 5
    raise SystemExit(
        f"fx_visibility.py needs transformers.utils.fx, which transformers "
        f"{transformers.__version__} does not provide. Install transformers<5 "
        f"(for example 4.46) to run this script.") from exc
from torch.fx.passes.shape_prop import ShapeProp


def mechanism(op_id: str) -> str:
    cls = get_injector(op_id)
    if isinstance(cls, type) and issubclass(cls, (StaticFault, GradientHookFault,
                                                  _RequiresGradFault)):
        return "parameter_value"
    return "forward_path"


def probe_inputs(model, tok, arch):
    enc = tok(["a short probe sentence for tracing"], return_tensors="pt")
    if arch == "encoder":
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
    ids, mask = enc["input_ids"], enc["attention_mask"]
    with torch.no_grad():
        past = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1],
                     use_cache=True).past_key_values
    if hasattr(past, "to_legacy_cache"):
        past = past.to_legacy_cache()
    return {"input_ids": ids[:, -1:], "attention_mask": mask, "past_key_values": past}


def signature(model, inputs):
    """Operations, argument wiring and output shapes of every graph node.
    Parameter values do not enter the signature."""
    gm = symbolic_trace(model, input_names=list(inputs))
    ShapeProp(gm).propagate(*inputs.values())
    sig = []
    for n in gm.graph.nodes:
        meta = n.meta.get("tensor_meta")
        shape = tuple(meta.shape) if hasattr(meta, "shape") else None
        sig.append((n.op, str(n.target), tuple(str(a) for a in n.args), shape))
    return sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arch", choices=["encoder", "decoder"], required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[0])
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    cls = AutoModelForSequenceClassification if args.arch == "encoder" else AutoModelForCausalLM
    model = cls.from_pretrained(args.model, attn_implementation="eager").eval()
    if args.arch == "decoder":
        model.config.use_cache = True
    inputs = probe_inputs(model, tok, args.arch)
    clean = signature(model, inputs)

    results = {}
    for op_id, op in OPERATORS.items():
        if op.scope not in ("both", args.arch):
            continue
        entry = {"mechanism": mechanism(op_id)}
        try:
            with get_injector(op_id, layers=args.layers)(model):
                mutated = signature(model, inputs)
            entry["result"] = "visible" if mutated != clean else "not_visible"
        except Exception as e:  # noqa: BLE001
            entry["result"] = f"untraceable: {type(e).__name__}"
        results[op_id] = entry

    counts = {}
    for e in results.values():
        key = (e["mechanism"], e["result"].split(":")[0])
        counts.setdefault(key[0], {}).setdefault(key[1], 0)
        counts[key[0]][key[1]] += 1
    save({"model": args.model, "arch": args.arch, "torch": torch.__version__,
          "transformers": transformers.__version__, "kv_cache_traced": args.arch == "decoder",
          "per_operator": results, "counts_by_mechanism": counts,
          "mechanism_totals": {m: sum(1 for o in OPERATORS if mechanism(o) == m)
                               for m in ("parameter_value", "forward_path")}},
         f"fx_visibility_{args.arch}.json")


if __name__ == "__main__":
    main()
