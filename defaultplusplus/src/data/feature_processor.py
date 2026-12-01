"""Import path ``src.data.feature_processor`` for the research scripts.

Re-exports :mod:`defaultplusplus.processing.feature_processor`, so both
import paths name the same class.
"""
from defaultplusplus.processing.feature_processor import (  # noqa: F401
    CV_THRESHOLD,
    FeatureProcessor,
    apply_processing_in_fold,
    coefficient_of_variation,
)

__all__ = [
    "CV_THRESHOLD",
    "FeatureProcessor",
    "apply_processing_in_fold",
    "coefficient_of_variation",
]
