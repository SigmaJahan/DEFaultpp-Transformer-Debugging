"""TrainingMetrics: loss, step time and peak memory per training step.

  train_loss         training loss of the step
  runtime_step_time  wall-clock seconds of the step
  runtime_peak_mem   peak memory allocation in MB. On CUDA this is the
                     peak allocated device memory since the previous
                     step. On other devices it is the peak resident set
                     size of the process.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, Optional

import torch

from .base import MetricModule


def _process_peak_rss_mb() -> Optional[float]:
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports kilobytes.
    return peak / (1024 ** 2) if sys.platform == "darwin" else peak / 1024


class TrainingMetrics(MetricModule):
    """Collect loss, step time and peak memory."""

    STEP_KEYS = ("train_loss", "runtime_step_time", "runtime_peak_mem")

    def collect(
        self,
        *,
        loss: Any = None,
        model: Optional[torch.nn.Module] = None,
        step_time: Optional[float] = None,
        **kwargs,
    ) -> Dict[str, float]:
        metrics: Dict[str, float] = {}

        if loss is not None:
            value = float(loss.detach().item()) if isinstance(loss, torch.Tensor) else float(loss)
            metrics['train_loss'] = value

        if step_time is not None and step_time > 0:
            metrics['runtime_step_time'] = float(step_time)

        device = torch.device('cpu')
        if model is not None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                pass
        if device.type == 'cuda':
            metrics['runtime_peak_mem'] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            torch.cuda.reset_peak_memory_stats(device)
        else:
            peak = _process_peak_rss_mb()
            if peak is not None:
                metrics['runtime_peak_mem'] = float(peak)

        return metrics
