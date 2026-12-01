"""Training-time feature extraction.

Public entry points:

    ModelInspector       discovers transformer structure from any
                         HuggingFace encoder or decoder model.
    MetricCollector      runs the metric modules each step and records
                         the feature-schema metrics.
    StepRecorder         per-step rows of the feature-schema metrics.
    schema_columns       the feature column names for an architecture.
    feature_construction layer, epoch and training-phase aggregation that
                         produces the diagnostic model's fixed-length
                         feature vector.
"""

from .aggregator import EpochAggregator, RunningMetrics
from .collector import MetricCollector
from .feature_construction import (
    EpochTrace,
    LayerInternalTrace,
    StepTrace,
    TrainingTrace,
    assert_feature_dim_invariants,
    build_feature_vector,
    expected_feature_dim,
)
from .inspector import ModelInspector
from .feature_schema import StepRecorder, build_schema_features, schema_columns

__all__ = [
    "ModelInspector",
    "MetricCollector",
    "EpochAggregator",
    "RunningMetrics",
    "StepRecorder",
    "schema_columns",
    "build_schema_features",
    "TrainingTrace",
    "LayerInternalTrace",
    "StepTrace",
    "EpochTrace",
    "assert_feature_dim_invariants",
    "expected_feature_dim",
    "build_feature_vector",
]
