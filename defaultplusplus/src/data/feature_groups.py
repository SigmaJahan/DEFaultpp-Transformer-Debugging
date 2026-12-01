"""Import path ``src.data.feature_groups`` for the research scripts.

Re-exports :mod:`defaultplusplus.processing.feature_groups`.
"""
from defaultplusplus.processing.feature_groups import (  # noqa: F401
    STRUCTURAL_GROUPS,
    NON_STRUCTURAL_GROUPS,
    SUBSYSTEM_GROUPS,
    assign_feature_to_group,
    build_group_indices,
    get_group_sizes,
)

__all__ = [
    "STRUCTURAL_GROUPS",
    "NON_STRUCTURAL_GROUPS",
    "SUBSYSTEM_GROUPS",
    "assign_feature_to_group",
    "build_group_indices",
    "get_group_sizes",
]
