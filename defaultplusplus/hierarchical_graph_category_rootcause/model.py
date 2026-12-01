"""Research-side import path for the DEFault++ diagnostic model.

The class lives in :mod:`defaultplusplus.diagnosis.model` so that the
installable package can pickle it under one module path. This module
re-exports it for ``from hierarchical_graph_category_rootcause.model
import HierarchicalDiagnosisModel``.
"""
from defaultplusplus.diagnosis.model import HierarchicalDiagnosisModel  # noqa: F401

__all__ = ["HierarchicalDiagnosisModel"]
