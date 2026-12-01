"""Fold-local feature processing for the diagnostic model.

The input is the fixed-length feature vector of each run. Processing has
a filtering step followed by the grouping the diagnostic model needs.

  1. CV filter          drop near-constant columns, those whose
                        coefficient of variation std / |mean| on the
                        training fold is below 0.01. A column with zero
                        standard deviation is dropped. A column with zero
                        mean and nonzero standard deviation has an
                        infinite CV and is kept.
  2. Group assignment   route each kept column to its feature group
                        (:mod:`feature_groups`).

Missing measurements (NaN) are ignored when the CV is computed. The MLP
encoders need finite inputs, so a kept column's remaining NaN values are
filled with the median of that column over the fault-free training runs
(``is_faulty`` false), or over all training runs when no fault-free run
has a value. All statistics are fit on the training fold only.

Usage::

    processor = FeatureProcessor(arch="encoder")
    processor.fit(X_train, feature_names, is_faulty_train)
    X_clean, names, group_indices = processor.transform(X_test, feature_names)
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .feature_groups import assign_feature_to_group

CV_THRESHOLD = 0.01


def coefficient_of_variation(values: np.ndarray) -> float:
    """Return std / |mean| of the finite values, ``inf`` for zero mean, NaN when empty."""
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    std = float(vals.std())
    mean = float(vals.mean())
    if std == 0.0:
        return 0.0
    if mean == 0.0:
        return float("inf")
    return std / abs(mean)


class FeatureProcessor:
    """CV filter and feature-group assignment, fit inside one CV fold.

    Attributes (set after fit):
        feature_names_out_  : list[str]  kept feature names
        group_indices_out_  : dict[str, list[int]]  group -> column indices
        processing_log_     : dict  what each step dropped or filled
    """

    def __init__(self, arch: str):
        if arch not in ("encoder", "decoder"):
            raise ValueError(f"arch must be 'encoder' or 'decoder', got {arch!r}")
        self.arch = arch
        self._fitted = False
        self._keep: list[str] = []
        self._dropped_cv: list[str] = []
        self._fill_values: dict[str, float] = {}
        self.feature_names_out_: list[str] = []
        self.group_indices_out_: dict[str, list[int]] = {}
        self.processing_log_: dict = {}

    def fit(self,
            X: np.ndarray,
            feature_names: list[str],
            is_faulty: Optional[np.ndarray] = None) -> "FeatureProcessor":
        """Fit on the training fold.

        Args:
            X: ``(n_runs, n_features)`` training matrix, NaN where a
               metric was not measured.
            feature_names: column names of ``X``.
            is_faulty: boolean or 0/1 array, true for runs with a fault.
               Fault-free runs supply the median used to fill missing
               values. When omitted, all training runs are used.
        """
        X = np.asarray(X, dtype=np.float64)
        if X.shape[1] != len(feature_names):
            raise ValueError(f"X has {X.shape[1]} columns but {len(feature_names)} names")

        keep_idx = []
        self._dropped_cv = []
        for j, name in enumerate(feature_names):
            cv = coefficient_of_variation(X[:, j])
            if np.isnan(cv) or cv < CV_THRESHOLD:
                self._dropped_cv.append(name)
            else:
                keep_idx.append(j)
        self._keep = [feature_names[j] for j in keep_idx]

        if is_faulty is None:
            clean = np.ones(X.shape[0], dtype=bool)
        else:
            clean = ~np.asarray(is_faulty).astype(bool)
            if clean.shape[0] != X.shape[0]:
                raise ValueError("is_faulty must have one entry per training run")
        self._fill_values = {}
        for j in keep_idx:
            col = X[:, j]
            if np.isfinite(col).all():
                continue
            ref = col[clean & np.isfinite(col)]
            if ref.size == 0:
                ref = col[np.isfinite(col)]
            self._fill_values[feature_names[j]] = float(np.median(ref))

        self.feature_names_out_ = list(self._keep)
        self.group_indices_out_ = {}
        for idx, name in enumerate(self.feature_names_out_):
            group = assign_feature_to_group(name)
            if group is not None:
                self.group_indices_out_.setdefault(group, []).append(idx)
        self._fitted = True
        self.processing_log_ = {
            "arch": self.arch,
            "features_in": len(feature_names),
            "cv_filter": {"threshold": CV_THRESHOLD, "n_dropped": len(self._dropped_cv),
                          "dropped": self._dropped_cv[:20]},
            "missing_filled": {"n_cols": len(self._fill_values)},
            "group_counts": {g: len(i) for g, i in sorted(self.group_indices_out_.items())},
            "features_out": len(self.feature_names_out_),
        }
        return self

    def transform(self,
                  X: np.ndarray,
                  feature_names: list[str]) -> tuple[np.ndarray, list[str], dict]:
        """Apply the fitted processing. Returns ``(X_clean, names, group_indices)``."""
        if not self._fitted:
            raise RuntimeError("Call fit() before transform()")
        X = np.asarray(X, dtype=np.float64)
        if X.shape[1] != len(feature_names):
            raise ValueError(f"X has {X.shape[1]} columns but {len(feature_names)} names")
        position = {name: j for j, name in enumerate(feature_names)}
        out = np.empty((X.shape[0], len(self._keep)), dtype=np.float64)
        for k, name in enumerate(self._keep):
            col = X[:, position[name]].copy()
            bad = ~np.isfinite(col)
            if bad.any():
                col[bad] = self._fill_values.get(name, np.nan)
            out[:, k] = col
        return out.astype(np.float32), self.feature_names_out_, self.group_indices_out_

    def fit_transform(self,
                      X: np.ndarray,
                      feature_names: list[str],
                      is_faulty: Optional[np.ndarray] = None
                      ) -> tuple[np.ndarray, list[str], dict]:
        """Fit and transform in one call."""
        self.fit(X, feature_names, is_faulty)
        return self.transform(X, feature_names)


def apply_processing_in_fold(
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    is_faulty: np.ndarray,
    arch: str,
) -> tuple[np.ndarray, np.ndarray, list[str], dict, dict]:
    """Fit the processor on the training fold and transform both splits.

    ``is_faulty`` marks the faulty training runs (the Level 1 detection
    label, 1 for faulty). Pass it at every level, including the category
    and root-cause levels, so missing values are filled from fault-free
    runs. Missing values in ``X_train`` and ``X_test`` must be NaN.

    Returns ``(X_train_clean, X_test_clean, feature_names_out,
    group_indices, log)``.
    """
    processor = FeatureProcessor(arch=arch)
    X_tr, names, group_idx = processor.fit_transform(X_train, feature_names, is_faulty)
    X_te, _, _ = processor.transform(X_test, feature_names)
    return X_tr, X_te, names, group_idx, processor.processing_log_
