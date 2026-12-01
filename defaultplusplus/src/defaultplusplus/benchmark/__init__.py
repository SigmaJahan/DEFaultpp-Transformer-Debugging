"""Benchmark construction: assemble DEFault-bench from DEForm mutants.

The construction runs once and produces the labeled dataset that the
diagnostic model trains on. For every fault configuration:

  1. Verify the configuration structurally (DEForm verifier).
  2. Run a clean fine-tuning pass and a paired faulty fine-tuning pass
     for each of the n=5 matched seeds, sharing all training settings.
  3. Apply the sign-flip permutation test to the per-seed metrics.
     Killed mutants become faulty rows with the injected category and
     root-cause labels. Surviving mutants are discarded and recorded in
     the discard log.
  4. Store the features measured on the faulty runs, averaged over
     seeds.

The correct class comes from clean variants of each base model, ``k``
per base model with ``k`` killed mutants.

Modules:

  config_grid       enumerate the configuration grid (model x task x
                    operator x layer x setting x seed).
  runner            single-configuration driver for one paired-seeds run.
  dataset_writer    append faulty and correct rows to the dataset CSV.
  task_metrics      the kill-test metric of each task.
  cli               the ``defaultpp-benchmark`` command.
"""

from .config_grid import (
    BenchmarkSpec,
    enumerate_configurations,
    severity_to_param,
)
from .runner import run_one_configuration, RunOutcome
from .dataset_writer import DatasetWriter

__all__ = [
    "BenchmarkSpec",
    "enumerate_configurations",
    "severity_to_param",
    "run_one_configuration",
    "RunOutcome",
    "DatasetWriter",
]
