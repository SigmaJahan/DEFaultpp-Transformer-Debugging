"""LLM fault localization on the eleven real-world faults.

Step 1 (``prompts``) writes one prompt per real-world case.

Each prompt gives the model:
  * the buggy code path of the reproduction, with docstrings and comments
    removed, the fixed path and any reference computation removed, and the
    word "buggy" removed from identifiers,
  * the helper functions that code calls,
  * the observed symptom from the case metadata,
  * the DEFault++ fault categories and the root causes of each category.

Each prompt withholds the issue title, issue and fix URLs, source
repository, root-cause summary, issue summary, the Level 2 fault family,
the fixed code path and the DEFault++ labels.

Step 2 (``score``) reads one model's answers, a JSON file
{"<case slug>": {"category": "...", "root_cause": "..."}}, and counts
correct categories and root causes against the ``defaultpp_category`` and
``defaultpp_root_cause`` fields in ``realworld_evaluation/metadata`` (the
labels assigned to each real-world fault). A root cause counts as correct
only when the category is also correct.

These counts use the eleven real-world cases as the denominator, so they
are not comparable with Level 1 F1 on DEFault-bench.

Usage:
    python experiments/llm_localization.py prompts --out prompts/
    python experiments/llm_localization.py score --answers answers_model_a.json
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from common import REPO, save
from defaultplusplus.deform import root_cause_label_space

META = REPO / "realworld_evaluation" / "metadata"
COMMON = REPO / "realworld_evaluation" / "common.py"

# Identifiers that name the corrected computation. Statements that use them,
# and anything computed from them, are left out of the prompt.
WITHHELD_MARKERS = ("fixed", "reference", "reproduced")
DROPPED_CALLS = {"CaseResult", "BenchmarkCase", "CaseMetadata"}


def _value(x) -> str:
    return x.value if hasattr(x, "value") else str(x)


def taxonomy_text() -> str:
    space = root_cause_label_space("decoder")
    rows = sorted((_value(cat), sorted(_value(r) for r in rcs)) for cat, rcs in space.items())
    return "\n".join(f"- {cat}: {', '.join(rcs)}" for cat, rcs in rows)


def _withheld(name: str) -> bool:
    return any(m in name.lower() for m in WITHHELD_MARKERS)


def _rename(name: str) -> str:
    if name == "buggy":
        return "result"
    return name.replace("buggy_", "").replace("_buggy", "")


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


class _Clean(ast.NodeTransformer):
    """Remove docstrings, the ``buggy`` switch and buggy/fixed naming."""

    def _strip_doc(self, node):
        body = node.body
        if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
        return node

    def visit_FunctionDef(self, node):
        self._strip_doc(node)
        node.name = _rename(node.name)
        node.args.args = [a for a in node.args.args if a.arg != "buggy"]
        if isinstance(node.returns, ast.Name) and node.returns.id in DROPPED_CALLS:
            node.returns = None
        self.generic_visit(node)
        return node

    def visit_IfExp(self, node):
        if isinstance(node.test, ast.Name) and node.test.id == "buggy":
            return self.visit(node.body)
        self.generic_visit(node)
        return node

    def visit_Call(self, node):
        node.keywords = [k for k in node.keywords if k.arg != "buggy"]
        self.generic_visit(node)
        return node

    def visit_Name(self, node):
        node.id = _rename(node.id)
        return node

    def visit_arg(self, node):
        node.arg = _rename(node.arg)
        return node


def _slice_body(body: list[ast.stmt]) -> list[ast.stmt]:
    """Keep the statements of ``body`` that do not depend on withheld names."""
    dropped: set[str] = set()
    kept = []
    for stmt in body:
        used = _names(stmt)
        if any(_withheld(n) for n in used) or used & dropped or used & DROPPED_CALLS:
            for t in ast.walk(stmt):
                if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                    dropped.add(t.id)
            continue
        kept.append(stmt)
    return kept or [ast.Pass()]


def buggy_code(case_file: Path) -> str:
    """Return the buggy code path of one case as plain source."""
    tree = ast.parse(case_file.read_text())
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and not _withheld(n.name)]
    for fn in funcs:
        if fn.name == "run" or fn.name.endswith("_path"):
            fn.body = _slice_body(fn.body)
    common = {n.name: n for n in ast.parse(COMMON.read_text()).body if isinstance(n, ast.FunctionDef)}
    needed: set[str] = set()
    frontier = [n for fn in funcs for n in _names(fn)]
    while frontier:
        name = frontier.pop()
        if name in common and name not in needed:
            needed.add(name)
            frontier.extend(_names(common[name]))
    helpers = [fn for name, fn in common.items() if name in needed]
    module = ast.Module(body=helpers + funcs, type_ignores=[])
    module = ast.fix_missing_locations(_Clean().visit(module))
    body = "\n\n\n".join(ast.unparse(n) for n in module.body)
    header = "import numpy as np\n\n"
    if "Array" in body:
        header += "Array = np.ndarray\n\n"
    return header + "\n" + body + "\n"


def write_prompts(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for meta_path in sorted(META.glob("issue_*.json")):
        meta = json.loads(meta_path.read_text())
        code = buggy_code(REPO / meta["local_reproduction"]["case_file"])
        prompt = (
            "A transformer program shows this symptom during training or inference:\n"
            f"{meta['symptom']}\n\n"
            "Here is a minimal reproduction of the faulty code:\n"
            f"```python\n{code}```\n\n"
            "Fault categories and their root causes:\n"
            f"{taxonomy_text()}\n\n"
            "Answer with JSON only: {\"category\": <one category>, \"root_cause\": <one root cause of that category>}."
        )
        (out / f"{meta['local_reproduction']['runner_slug']}.txt").write_text(prompt)
        count += 1
    print(f"wrote {count} prompts to {out}")


def load_labels() -> dict[str, dict[str, str]]:
    labels = {}
    for meta_path in sorted(META.glob("issue_*.json")):
        meta = json.loads(meta_path.read_text())
        labels[meta["local_reproduction"]["runner_slug"]] = {
            "category": meta["defaultpp_category"],
            "root_cause": meta["defaultpp_root_cause"],
        }
    return labels


def score(answers: str) -> dict:
    ans, lab = json.loads(Path(answers).read_text()), load_labels()
    cat_ok = {s: ans.get(s, {}).get("category") == l["category"] for s, l in lab.items()}
    rc_ok = {s: cat_ok[s] and ans.get(s, {}).get("root_cause") == l["root_cause"] for s, l in lab.items()}
    return {"n_cases": len(lab), "category_correct": sum(cat_ok.values()),
            "root_cause_correct": sum(rc_ok.values()), "per_case": {"category": cat_ok, "root_cause": rc_ok}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prompts", "score"])
    ap.add_argument("--out", default="prompts")
    ap.add_argument("--answers")
    a = ap.parse_args()
    if a.step == "prompts":
        write_prompts(Path(a.out))
    else:
        if not a.answers:
            ap.error("score needs --answers")
        save(score(a.answers), f"llm_localization_{Path(a.answers).stem}.json")


if __name__ == "__main__":
    main()
