"""Per-epoch running statistics and the rolling window for gradient statistics."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class OnlineStatistic:
    """Running mean and variance (Welford's algorithm)."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float):
        if value is None or math.isnan(value) or math.isinf(value):
            return
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    @property
    def variance(self) -> float:
        if self.count <= 1:
            return 0.0
        return self.m2 / (self.count - 1)

    def reset(self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0


class EpochAggregator:
    """Per-epoch mean, variance and count of every step measurement.

    The epoch records are kept for inspection. The feature vector is
    built from the per-step rows in :class:`StepRecorder`.
    """

    def __init__(self):
        self.current_epoch_stats: Dict[str, OnlineStatistic] = {}
        self.metric_history: Dict[str, List[Tuple[int, float]]] = defaultdict(list)

    def update(self, metrics: Dict[str, float]):
        for key, value in metrics.items():
            if not isinstance(value, (int, float)):
                continue
            stat = self.current_epoch_stats.setdefault(key, OnlineStatistic())
            stat.update(float(value))

    def finalize_epoch(self, epoch_index: int) -> Dict[str, float]:
        summary: Dict[str, float] = {'epoch': epoch_index}
        for key, stat in self.current_epoch_stats.items():
            summary[f'{key}_mean'] = stat.mean
            summary[f'{key}_var'] = stat.variance
            summary[f'{key}_count'] = stat.count
            self.metric_history[key].append((epoch_index + 1, stat.mean))
        self.current_epoch_stats = {}
        return summary

    def reset(self):
        self.current_epoch_stats = {}
        self.metric_history = defaultdict(list)


class RunningMetrics:
    """Statistics over the most recent ``window_size`` values of a metric."""

    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        self.histories: Dict[str, deque] = defaultdict(lambda: deque(maxlen=window_size))

    def update(self, name: str, value: float):
        if value is None or not math.isfinite(float(value)):
            return
        self.histories[name].append(float(value))

    def count(self, name: str) -> int:
        return len(self.histories.get(name, ()))

    def get_variance(self, name: str) -> float:
        """Population variance of the window."""
        history = self.histories.get(name)
        if history is None or len(history) < 2:
            return math.nan
        return float(np.var(history))

    def get_mean(self, name: str) -> float:
        history = self.histories.get(name)
        if history is None or len(history) == 0:
            return math.nan
        return float(np.mean(history))

    def get_noise_scale(self, name: str) -> float:
        """Variance of the window divided by its mean."""
        mean = self.get_mean(name)
        if not math.isfinite(mean) or mean <= 0:
            return math.nan
        return self.get_variance(name) / mean

    def get_volatility(self, name: str) -> float:
        """Standard deviation of the step-to-step changes within the window."""
        history = self.histories.get(name)
        if history is None or len(history) < 3:
            return math.nan
        return float(np.std(np.diff(np.asarray(history, dtype=np.float64))))

    def reset(self):
        self.histories = defaultdict(lambda: deque(maxlen=self.window_size))
