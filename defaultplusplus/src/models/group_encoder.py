"""Research-side import path for the feature-group encoder.

The implementations live in :mod:`defaultplusplus.diagnosis._group_encoder`
so that the installable package can pickle them under one module path.
This module re-exports them for ``from src.models.group_encoder import ...``.
"""
from defaultplusplus.diagnosis._group_encoder import (  # noqa: F401
    GraphAggregator,
    GroupEncoder,
)

__all__ = [
    "GraphAggregator",
    "GroupEncoder",
]
