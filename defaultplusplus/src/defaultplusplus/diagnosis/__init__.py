"""The DEFault++ diagnostic model. It has feature-group encoders,
FPG message passing, detection and categorization heads, and the
prototype classifier for root-cause diagnosis."""
from __future__ import annotations

from .model import HierarchicalDiagnosisModel

__all__ = ["HierarchicalDiagnosisModel"]
