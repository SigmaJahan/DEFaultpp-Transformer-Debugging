"""Append labeled instances produced by the benchmark runner.

DEFault-bench holds two kinds of rows.

  faulty rows   one per killed mutant, with ``label = "faulty"``,
                ``is_faulty = 1``, the injected fault category and the
                injected root cause.
  correct rows  one per retained clean variant, with
                ``label = "correct"``, ``is_faulty = 0`` and empty category
                and root-cause labels.

Surviving mutants are discarded before the benchmark is built. The writer
refuses them, and :func:`survivor_record` gives the entry the CLI writes
to the discard log instead. That entry carries the survivor's features
and its injected labels, so survivors can be scored later.

Each row is one configuration. Its features are measured on its own runs
(the faulty runs for a faulty row, the variant runs for a correct row) and
averaged over the matched seeds, so a row is one example. The features of
each row's matched clean runs go to a separate reference file
(``<stem>.reference.csv``) with the same columns.
The columns follow the DEFault-bench schema that the training driver
reads (``{arch}_dataset.csv``).
"""
from __future__ import annotations

import csv
import json
import os
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from ..deform.fault_config import CorrectSample, Mutant
from ..deform.operators import OPERATORS


class DatasetWriter:
    """Append labeled instances to a CSV file.

    Each row is flushed and fsynced before returning, so an interrupted
    job can be restarted without partial-row recovery.

    Attributes:
        shard_path: CSV file this writer appends to. The file is
                    created on the first write with a header row.
    """

    def __init__(self,
                 shard_path: Path | str,
                 fixed_columns: Iterable[str] = (),
                 arch: str = "",
                 seeds: Iterable[int] = ()):
        """Create a writer.

        Args:
            shard_path:    target CSV file. Parent directories are
                           created on first write.
            arch:          ``encoder`` or ``decoder``.
            seeds:         the matched seeds whose runs each row averages.
            fixed_columns: feature column names. The header is built
                           on first write as ``identifier_columns +
                           label_columns + tuple(fixed_columns)``. Pass
                           the fixed feature-name list so all shard
                           writers share the same column order.
        """
        self.shard_path = Path(shard_path)
        self._fixed_columns = tuple(fixed_columns)
        self._arch = arch
        self._seeds = ",".join(str(x) for x in seeds)
        self.reference_path = self.shard_path.with_name(f"{self.shard_path.stem}.reference.csv")
        self._lock = threading.Lock()
        self._header_written = self.shard_path.exists() and self.shard_path.stat().st_size > 0
        self._reference_header_written = (self.reference_path.exists()
                                          and self.reference_path.stat().st_size > 0)

    # ── Public API ───────────────────────────────────────────────────────
    def append(self, mutant: Mutant) -> None:
        """Append one killed mutant as a faulty row.

        Raises:
            ValueError: when the mutant survived the kill test.
        """
        if not mutant.killed:
            raise ValueError(f"{mutant.config.config_id()} survived the kill test; "
                             "surviving mutants go to the discard log")
        row = self._row_from_mutant(mutant)
        self._write_row(row)
        self._write_reference(row["Identifier"], mutant.reference_vector)

    def append_correct_sample(self, sample: "CorrectSample") -> None:
        """Append one retained clean variant as a correct-class CSV row.

        The row carries ``label = "correct"``, ``is_faulty = 0`` and empty
        category and root-cause labels, since a correct sample has no
        fault. The feature columns come from the variant runs.

        Raises:
            ValueError: when the variant was not retained.
        """
        if not sample.retained:
            raise ValueError(f"{sample.variant.config_id()} was not retained")
        row = self._row_from_correct_sample(sample)
        self._write_row(row)
        self._write_reference(row["Identifier"], sample.reference_vector)

    def _write_row(self, row: dict[str, Any]) -> None:
        with self._lock:
            self._ensure_parent()
            mode = "a" if self._header_written else "w"
            with open(self.shard_path, mode, newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=self._fieldnames())
                if not self._header_written:
                    writer.writeheader()
                    self._header_written = True
                writer.writerow(row)
                fh.flush()
                os.fsync(fh.fileno())

    def _write_reference(self, identifier: str, vector: dict | None) -> None:
        """Append the matched clean runs' features of one dataset row.

        The reference file ``<stem>.reference.csv`` holds one row per
        dataset row, keyed by ``Identifier``, with the same feature
        columns. For a faulty row the reference is the clean runs trained
        next to the mutant under the same seeds. For a correct row it is
        the base runs the clean variant was tested against.
        """
        if vector is None:
            return
        row = {"Identifier": identifier}
        row.update({col: vector.get(col) for col in self._fixed_columns})
        with self._lock:
            mode = "a" if self._reference_header_written else "w"
            with open(self.reference_path, mode, newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=["Identifier", *self._fixed_columns])
                if not self._reference_header_written:
                    writer.writeheader()
                    self._reference_header_written = True
                writer.writerow(row)
                fh.flush()
                os.fsync(fh.fileno())

    def append_status(self, mutant: Mutant, status_dir: Path | str) -> None:
        """Drop a per-mutant status JSON next to the shard.

        The runner already writes a status file when configured to; this
        helper is a convenience for callers that do not pass an output
        directory directly to the runner.
        """
        out = Path(status_dir)
        out.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(mutant.config),
            "p_value": mutant.p_value,
            "killed": mutant.killed,
            "clean_metrics": list(mutant.clean_metrics),
            "faulty_metrics": list(mutant.faulty_metrics),
            "rejected_reason": mutant.rejected_reason,
        }
        with open(out / f"{mutant.config.config_id()}.status.json", "w") as f:
            json.dump(payload, f, indent=2)

    # ── Helpers ──────────────────────────────────────────────────────────
    def _ensure_parent(self) -> None:
        self.shard_path.parent.mkdir(parents=True, exist_ok=True)

    def _identifier_columns(self) -> tuple[str, ...]:
        return (
            "Identifier",
            "arch",
            "model_name",
            "dataset_name",
            "seed",
            "operator_id",
            "layer_idx",
            "severity",
            "severity_params",
        )

    def _label_columns(self) -> tuple[str, ...]:
        return (
            "label",
            "is_faulty",
            "killed",
            "fault_category",
            "fault_subcategory",
            "p_value",
        )

    def _fieldnames(self) -> list[str]:
        return list(self._identifier_columns() + self._label_columns()
                    + self._fixed_columns)

    def _row_from_mutant(self, mutant: Mutant) -> dict[str, Any]:
        config = mutant.config
        op = OPERATORS.get(config.operator_id)
        row: dict[str, Any] = {
            "Identifier": config_key(config.config_id(), config.seed),
            "arch": self._arch,
            "model_name": config.model,
            "dataset_name": config.task,
            "seed": self._seeds or config.seed,
            "operator_id": config.operator_id,
            "layer_idx": ",".join(str(i) for i in config.layers),
            "severity": config.severity,
            "severity_params": json.dumps({"value": config.param_value}),
            "label": "faulty",
            "is_faulty": 1,
            "killed": 1,
            "fault_category": op.component.value if op is not None else "",
            "fault_subcategory": op.root_cause if op is not None else "",
            "p_value": mutant.p_value,
        }
        if mutant.feature_vector:
            for col in self._fixed_columns:
                row[col] = mutant.feature_vector.get(col)
        return row

    def _row_from_correct_sample(self, sample: CorrectSample) -> dict[str, Any]:
        variant = sample.variant
        row: dict[str, Any] = {
            "Identifier": variant.config_id(),
            "arch": self._arch,
            "model_name": variant.model,
            "dataset_name": variant.task,
            "seed": self._seeds or variant.variant_seed,
            "operator_id": "",
            "layer_idx": "",
            "severity": "",
            "severity_params": "",
            "label": "correct",
            "is_faulty": 0,
            "killed": 0,
            "fault_category": "",
            "fault_subcategory": "",
            "p_value": sample.p_value,
        }
        if sample.feature_vector:
            for col in self._fixed_columns:
                row[col] = sample.feature_vector.get(col)
        return row


def config_key(config_id: str, seed: int) -> str:
    """Configuration identifier without its seed, shared by all seeds."""
    return config_id.replace(f"_seed{seed}", "")


def survivor_record(mutant: Mutant) -> dict[str, Any]:
    """Discard-log entry for a mutant that survived the kill test.

    Besides the run summary, the entry holds the survivor's features (the
    faulty-run features averaged over seeds, keyed by the same column
    names as the dataset rows) and its injected labels
    (``fault_category``, ``fault_subcategory``) from the operator.
    """
    op = OPERATORS.get(mutant.config.operator_id)
    return {
        "config_id": mutant.config.config_id(),
        "operator_id": mutant.config.operator_id,
        "model": mutant.config.model,
        "task": mutant.config.task,
        "severity": mutant.config.severity,
        "layers": list(mutant.config.layers),
        "param_value": mutant.config.param_value,
        "status": "survived",
        "reason": (f"kill test not met (p={mutant.p_value:.5g})"
                   if mutant.p_value is not None else "kill test not met"),
        "p_value": mutant.p_value,
        "clean_metrics": list(mutant.clean_metrics),
        "faulty_metrics": list(mutant.faulty_metrics),
        "fault_category": op.component.value if op is not None else "",
        "fault_subcategory": op.root_cause if op is not None else "",
        "features": dict(mutant.feature_vector or {}),
    }
