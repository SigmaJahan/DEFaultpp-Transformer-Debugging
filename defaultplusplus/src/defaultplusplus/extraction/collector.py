"""MetricCollector: runs the metric modules each step and records the feature-schema metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional

import torch

from .inspector import ModelInspector
from .aggregator import EpochAggregator, RunningMetrics
from .feature_schema import StepRecorder, schema_columns
from .sublayer_capture import SublayerCapture
from .metrics.training import TrainingMetrics
from .metrics.gradient import GradientMetrics
from .metrics.attention import AttentionMetrics
from .metrics.structural import StructuralMetrics
from .metrics.logit import CalibrationAccumulator, LogitMetrics
from .metrics.positional import PositionalMetrics
from .metrics.cache import CacheMetrics
from ..config import ExtractionConfig


class MetricCollector:
    """Run every metric module on each training step of one run.

    Each step produces one dictionary of measurements. The feature-schema
    metrics in it are appended to :attr:`step_recorder`, which keeps one
    row per step for the layer, epoch and phase aggregation at the end
    of the run. :attr:`epoch_aggregator` keeps a per-epoch mean and
    variance of every measurement for inspection.
    """

    def __init__(
        self,
        inspector: ModelInspector,
        config: Optional[ExtractionConfig] = None,
    ):
        self.inspector = inspector
        self.config = config or ExtractionConfig()

        # Forward hooks on each layer and its attention, FFN, LayerNorm
        # and Q/K/V modules. ``FeatureExtractor`` installs them.
        self.sublayer_capture = SublayerCapture(inspector)

        self._modules = [
            TrainingMetrics(inspector),
            GradientMetrics(inspector, self.config),
            AttentionMetrics(inspector, self.config),
            StructuralMetrics(inspector, self.config),
            LogitMetrics(inspector, self.config),
            PositionalMetrics(inspector, self.config),
        ]
        if inspector.arch_family == 'decoder':
            self._modules.append(CacheMetrics(inspector, self.config))

        self.epoch_aggregator = EpochAggregator()
        self.running_metrics = RunningMetrics(window_size=self.config.gradient_window)
        self.step_recorder = StepRecorder(inspector.arch_family,
                                               inspector.num_layers or len(inspector.layers))
        self.calibration = CalibrationAccumulator(self.config.ece_num_bins)

        self.batch_counter = 0
        self.epoch_metrics_history: List[Dict[str, float]] = []
        self.validation_history: List[Dict[str, float]] = []
        self.validation_metric_history: Dict[str, List] = defaultdict(list)

    def collect_step(
        self,
        *,
        loss: Any = None,
        model: Optional[torch.nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        outputs: Any = None,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        batch_idx: int = 0,
        epoch: int = 0,
        step_time: Optional[float] = None,
        attention_probe: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
    ) -> Dict[str, float]:
        """Collect metrics for a single training step.

        ``attention_probe``, when given, replaces the training forward as
        the source of attention metrics. It is called every
        ``attention_probe_interval`` steps, after every other module has
        read this step's captures, and returns step kwargs (``outputs``,
        ``input_ids``, ``attention_mask``, ``labels``) for a separate
        probe forward, or ``None`` to skip.
        """
        self.batch_counter += 1

        kwargs = dict(
            loss=loss, model=model, optimizer=optimizer, outputs=outputs,
            labels=labels, attention_weights=getattr(outputs, 'attentions', None),
            hidden_states=getattr(outputs, 'hidden_states', None),
            attention_mask=attention_mask, input_ids=input_ids,
            batch_idx=batch_idx, epoch=epoch, step_time=step_time,
            sublayer_capture=self.sublayer_capture,
        )

        metrics: Dict[str, float] = {}
        deferred = []
        for module in self._modules:
            if attention_probe is not None and module.requires_attention_weights:
                deferred.append(module)
                continue
            metrics.update(module.collect(**kwargs))

        if deferred and self.batch_counter % max(1, self.config.attention_probe_interval) == 0:
            # The probe forward overwrites the captures, so it runs only
            # after every other module has read them.
            self.sublayer_capture.clear()
            probe = attention_probe()
            if probe:
                probe_out = probe.get("outputs")
                probe_kwargs = dict(kwargs)
                probe_kwargs.update(probe)
                probe_kwargs["attention_weights"] = getattr(probe_out, "attentions", None)
                probe_kwargs["hidden_states"] = getattr(probe_out, "hidden_states", None)
                for module in deferred:
                    metrics.update(module.collect(**probe_kwargs))

        # Rolling-window gradient statistics over grad_norm_total.
        if 'grad_norm_total' in metrics:
            self.running_metrics.update('grad_norm_total', metrics['grad_norm_total'])
            window = self.running_metrics
            if window.count('grad_norm_total') >= 2:
                metrics['gradient_variance'] = window.get_variance('grad_norm_total')
                metrics['grad_noise_scale'] = window.get_noise_scale('grad_norm_total')
            if window.count('grad_norm_total') >= 3:
                metrics['grad_norm_volatility'] = window.get_volatility('grad_norm_total')

        self.step_recorder.record(metrics)
        self.epoch_aggregator.update(metrics)
        metrics['batch_idx'] = batch_idx
        metrics['epoch'] = epoch
        self.sublayer_capture.clear()
        return metrics

    def capture_gradients(self, model: torch.nn.Module) -> None:
        """Read the gradients now, for a loop that clears them before :meth:`collect_step`."""
        for module in self._modules:
            if isinstance(module, GradientMetrics):
                module.capture(model)

    def finalize_epoch(self, epoch_idx: int) -> Dict[str, float]:
        """Close the current epoch and return its per-metric mean and variance."""
        self.step_recorder.end_epoch()
        epoch_metrics = self.epoch_aggregator.finalize_epoch(epoch_idx)
        epoch_metrics['epoch'] = epoch_idx
        self.epoch_metrics_history.append(epoch_metrics.copy())
        return epoch_metrics

    def update_calibration(self, logits: torch.Tensor, labels: torch.Tensor,
                           attention_mask: Optional[torch.Tensor] = None) -> None:
        """Add one validation batch to the calibration error of the current validation pass."""
        self.calibration.update(logits, labels, attention_mask)

    def record_validation_metrics(self, epoch: int, metrics: Dict[str, float]):
        """Store the metrics of one validation checkpoint.

        When validation batches were passed to :meth:`update_calibration`
        since the previous checkpoint and ``metrics`` has no ``ece``, the
        calibration error of those batches is recorded as ``ece``.
        """
        metrics = dict(metrics)
        ece = self.calibration.value()
        if ece is not None and 'ece' not in metrics:
            metrics['ece'] = ece
        self.calibration.reset()
        prefixed = {f'val_{k}': v for k, v in metrics.items()}
        prefixed['epoch'] = epoch
        self.validation_history.append(prefixed)
        for key, value in prefixed.items():
            if key == 'epoch':
                continue
            self.validation_metric_history[key].append((epoch + 1, value))

    @property
    def feature_names(self) -> List[str]:
        """The feature column names for this model's architecture family."""
        return schema_columns(self.inspector.arch_family)

    def validate_feature_names(self, expected: List[str]) -> None:
        """Raise ``ValueError`` if :attr:`feature_names` differs from ``expected``."""
        live = self.feature_names
        missing = sorted(set(expected) - set(live))
        unexpected = sorted(set(live) - set(expected))
        if not missing and not unexpected:
            return
        parts = []
        if missing:
            parts.append(f"missing={missing[:8]}{'...' if len(missing) > 8 else ''}")
        if unexpected:
            parts.append(f"unexpected={unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")
        raise ValueError(
            "feature_names schema mismatch (live vs expected): "
            + "; ".join(parts)
            + f". Total live={len(live)}, expected={len(expected)}."
        )

    def reset(self):
        """Reset all state."""
        self.epoch_aggregator.reset()
        self.step_recorder.reset()
        self.calibration.reset()
        self.epoch_metrics_history = []
        self.validation_history = []
        self.validation_metric_history = defaultdict(list)
        self.batch_counter = 0
        self.running_metrics.reset()
        # ``FeatureExtractor`` reinstalls the hooks on reuse.
        self.sublayer_capture.remove()
