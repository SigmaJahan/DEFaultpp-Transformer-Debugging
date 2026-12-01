"""DEForm: transformer fault-injection mutation engine.

Three pieces:

  operators        Catalog of mutation operators with three-letter IDs,
                   parameter grammar (B / EU / EL search types), and the
                   fault component they target.
  injection        Static and dynamic injection mechanisms. A
                   FaultInjector is a context manager that mutates the
                   model on enter and restores it on exit, so paired
                   clean / faulty runs can share one model object across
                   seeds.
  validation       Mutation-killing logic: structural verifier, the
                   exact one-sided sign-flip permutation test over five
                   matched seeds (the smallest n that admits an exact
                   one-sided test at alpha = 0.05, with minimum p-value
                   1 / 2^5 ≈ 0.031), the mutation score and the
                   clean-versus-clean false-positive rate.

The top-level :class:`FaultConfiguration` bundles a fault specification
``(model, task, unit, category, variant, layers, severity)``. The
:class:`Mutant` class is the per-config result: the killed flag, the
permutation-test p-value, and the features measured on the faulty runs.

The *correct* class is built from clean runs. :class:`CleanVariant`
describes a label-preserving variant of a clean base model, and
:func:`run_one_clean_variant` runs it against the base model with the same
kill test, retaining it as a :class:`CorrectSample` only when it stays
statistically indistinguishable from the base model.
:func:`select_clean_variants` keeps ``k`` such variants per base model.
"""

from .operators import (
    DECODER_ONLY_COMPONENTS,
    OPERATORS,
    Operator,
    OperatorComponent,
    OperatorSearchType,
    list_operators,
    operators_for_component,
    root_cause_label_space,
)
from .fault_config import (
    CleanVariant,
    CorrectSample,
    FaultConfiguration,
    Mutant,
)
from .clean_variants import (
    DEFAULT_HYPERPARAM_GRID,
    generate_clean_variants,
    run_one_clean_variant,
    select_clean_variants,
)
from .injection import FaultInjector, StaticFault, DynamicFault
from .operator_impls import (
    get_expected_modules,
    get_expected_parameter_names,
    get_injector,
)
from .validation import (
    StructuralVerifier,
    clean_false_positive_rate,
    is_killed,
    mutation_score,
    sign_flip_permutation_test,
)

__all__ = [
    "OPERATORS",
    "Operator",
    "OperatorComponent",
    "OperatorSearchType",
    "list_operators",
    "operators_for_component",
    "root_cause_label_space",
    "DECODER_ONLY_COMPONENTS",
    "FaultConfiguration",
    "Mutant",
    "CleanVariant",
    "CorrectSample",
    "generate_clean_variants",
    "run_one_clean_variant",
    "select_clean_variants",
    "DEFAULT_HYPERPARAM_GRID",
    "FaultInjector",
    "StaticFault",
    "DynamicFault",
    "get_injector",
    "get_expected_parameter_names",
    "get_expected_modules",
    "StructuralVerifier",
    "sign_flip_permutation_test",
    "is_killed",
    "mutation_score",
    "clean_false_positive_rate",
]
