"""Public feature-extraction API for fine-tuning runs.

The :class:`FeatureExtractor` is the user-facing entry point of the
package. It wraps :class:`ModelInspector` + :class:`MetricCollector`
behind a small, training-loop-friendly surface so a caller can attach
DEFault++ to an existing fine-tuning script without knowing the
internals.

Three usage shapes are supported:

  Manual training loop
  ────────────────────
      from defaultplusplus import FeatureExtractor

      fx = FeatureExtractor(model, arch="encoder")
      for epoch in range(num_epochs):
          for step, batch in enumerate(loader):
              t0 = time.time()
              outputs = model(**batch, output_attentions=True,
                              output_hidden_states=True)
              outputs.loss.backward()
              optimizer.step()
              fx.step(loss=outputs.loss, outputs=outputs,
                      input_ids=batch["input_ids"],
                      attention_mask=batch["attention_mask"],
                      labels=batch["labels"],
                      optimizer=optimizer,
                      step_time=time.time() - t0)
              optimizer.zero_grad()
          fx.epoch_end(epoch)
          for batch in val_loader:
              fx.update_validation_calibration(model(**batch).logits,
                                               batch["labels"])
          fx.record_validation(epoch, {"accuracy": val_accuracy})
      feature_vector = fx.finalize()

  HuggingFace Trainer
  ───────────────────
      from defaultplusplus.hf_callback import DEFaultPlusCallback

      trainer = Trainer(
          model=model, args=args, ...,
          callbacks=[DEFaultPlusCallback(arch="encoder",
                                         out_path="features.json")],
      )
      trainer.train()

  As a context manager
  ────────────────────
      with FeatureExtractor(model, arch="encoder") as fx:
          for epoch in ...:
              for step, batch in ...:
                  ...
                  fx.step(...)
              fx.epoch_end(epoch)
      # fx.feature_vector is populated on exit.

:meth:`FeatureExtractor.finalize` returns the fixed-length feature vector:
1,600 columns for encoders and 1,705 for decoders, named as in
:func:`defaultplusplus.extraction.feature_schema.schema_columns`. Every
column is computed from measurements of the run itself, aggregated by
layer, then epoch, then training phase
(:func:`defaultplusplus.extraction.feature_schema.build_schema_features`).
A column is NaN when its metric could not be measured in the run.
"""
from __future__ import annotations

import json
import logging
import math
import time
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

from .config import ExtractionConfig
from .extraction.collector import MetricCollector
from .extraction.inspector import ModelInspector
from .extraction.feature_schema import build_schema_features


logger = logging.getLogger(__name__)


# Architectural family aliases the extractor accepts on construction.
_FAMILY_ALIASES: dict[str, str] = {
    "encoder": "encoder",
    "bert": "encoder",
    "roberta": "encoder",
    "distilbert": "encoder",
    "decoder": "decoder",
    "gpt": "decoder",
    "gpt2": "decoder",
    "gpt-neo": "decoder",
    "causal-lm": "decoder",
}


def _ensure_eager_attention(model: nn.Module) -> None:
    """Switch ``model`` to eager attention so it can return attention weights.

    Fused kernels (``sdpa``, flash attention) return no attention
    weights, and transformers 5.x loads models with ``sdpa`` by default.
    The switch is logged because it changes the model's speed and
    memory use for the rest of the run.
    """
    cfg = getattr(model, "config", None)
    if cfg is None:
        return
    current = getattr(cfg, "_attn_implementation", None)
    if current in (None, "eager"):
        return
    try:
        if hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation("eager")
        else:  # transformers < 5
            cfg._attn_implementation = "eager"
    except Exception:
        logger.warning(
            "FeatureExtractor: could not switch the model from %r to eager "
            "attention. Attention features will be missing. Consider "
            "ExtractionConfig(attention_probe=True).", current, exc_info=True)
        return
    logger.warning(
        "FeatureExtractor: switched the model from %r to eager attention so "
        "attention metrics can be computed. Set "
        "ExtractionConfig(attention_probe=True) to keep fused attention, or "
        "force_eager_attention=False to leave the model unchanged.", current)


class FeatureExtractor(AbstractContextManager):
    """Collect DEFault++ training-time features from one fine-tuning run.

    Construct one extractor per fine-tuning run. The extractor inspects
    the model's structure on construction, then captures metrics on
    each call to :meth:`step` and marks epoch boundaries at each
    :meth:`epoch_end`. After the run, :meth:`finalize` returns the
    fixed-length feature vector that the diagnostic model consumes.

    Args:
        model:        any HuggingFace transformer (encoder or decoder
                      family).
        arch:         optional architectural family hint
                      (``"encoder"``, ``"decoder"``, or a model-family
                      alias). When omitted, the family is auto-detected
                      by :class:`ModelInspector`. Use this to fail
                      closed when the model belongs to an unsupported
                      family.
        config:       optional :class:`ExtractionConfig` overriding
                      collection thresholds, probe sizes and intervals.
        record_per_step: when True, the extractor keeps every per-step
                      metric dictionary in memory under
                      :attr:`step_history` for offline analysis. Off by
                      default to keep memory bounded on long runs.
    """

    SUPPORTED_FAMILIES: frozenset[str] = frozenset({"encoder", "decoder"})

    def __init__(self,
                 model: nn.Module,
                 arch: Optional[str] = None,
                 *,
                 config: Optional[ExtractionConfig] = None,
                 record_per_step: bool = False) -> None:
        self.model = model
        self.config = config or ExtractionConfig()
        self.record_per_step = record_per_step

        self.inspector = ModelInspector(model)
        detected_family = self.inspector.arch_family

        if arch is None:
            self.arch = detected_family
        else:
            requested = _FAMILY_ALIASES.get(arch.lower())
            if requested is None:
                raise ValueError(
                    f"Unknown arch hint {arch!r}. Pass one of "
                    f"{sorted(_FAMILY_ALIASES)} or omit to auto-detect.")
            if requested != detected_family:
                raise ValueError(
                    f"Requested arch={requested!r} but the inspector "
                    f"detected {detected_family!r}. Refusing to "
                    "continue: a wrong family hint silently corrupts "
                    "feature extraction.")
            self.arch = requested

        if self.arch not in self.SUPPORTED_FAMILIES:
            raise ValueError(
                f"Architecture family {self.arch!r} is not supported. "
                f"Supported families: {sorted(self.SUPPORTED_FAMILIES)}.")

        if not self.config.attention_probe and self.config.force_eager_attention:
            _ensure_eager_attention(model)

        self.collector = MetricCollector(self.inspector, self.config)

        # Install sublayer-boundary hooks now so subsequent forward passes
        # populate the capture dict in time for ``step``.
        self.collector.sublayer_capture.install()

        self.step_history: list[dict[str, float]] = []
        self.feature_vector: Optional[dict[str, float]] = None
        self._last_step_time: Optional[float] = None
        self._epoch_counter: int = 0
        self._closed: bool = False
        self._warned_no_attentions: bool = False

    # ── Public API ────────────────────────────────────────────────────────
    def step(self,
             *,
             loss: Any = None,
             outputs: Any = None,
             input_ids: Optional[torch.Tensor] = None,
             attention_mask: Optional[torch.Tensor] = None,
             labels: Optional[torch.Tensor] = None,
             optimizer: Optional[torch.optim.Optimizer] = None,
             step_time: Optional[float] = None,
             batch_idx: Optional[int] = None,
             epoch: Optional[int] = None,
             ) -> dict[str, float]:
        """Capture metrics for one training step.

        Call this after the backward pass and the optimizer step, before
        the gradients are cleared. If the loop clears them first, call
        :meth:`capture_gradients` while they are still present. The
        ``outputs`` object should carry attention weights (HuggingFace
        returns them when ``output_attentions=True`` is set on the call).

        Args:
            loss:           scalar loss tensor or ``float``. The collector
                            also accepts any object exposing ``.item()``.
            outputs:        HuggingFace model output. Reads ``attentions``
                            and ``hidden_states`` automatically.
            input_ids:      ``(batch, seq)`` token ids. Required for the
                            embedding, positional and cache metrics.
            attention_mask: optional ``(batch, seq)`` mask. Padding
                            positions are left out of token statistics.
            labels:         optional supervision tensor. Required for the
                            margin metric.
            optimizer:      optional active optimizer. Update ratios
                            are read from the model parameters.
            step_time:      wall-clock seconds for this step. If omitted,
                            the extractor measures the time since the
                            previous :meth:`step` call.
            batch_idx:      optional batch index inside the current
                            epoch. Defaults to the running step counter.
            epoch:          optional epoch index. Defaults to the
                            extractor's internal epoch counter, which is
                            incremented by :meth:`epoch_end`.

        Returns:
            The per-step metrics dictionary emitted by the collector.
        """
        if self._closed:
            raise RuntimeError("FeatureExtractor.step called after finalize()")

        if step_time is None:
            now = time.perf_counter()
            if self._last_step_time is not None:
                step_time = now - self._last_step_time
            self._last_step_time = now
        else:
            self._last_step_time = time.perf_counter()

        probe = None
        if self.config.attention_probe:
            def probe() -> Optional[dict[str, Any]]:
                return self._attention_probe(input_ids, attention_mask, labels)
        elif (outputs is not None and not self._warned_no_attentions
              and not getattr(outputs, "attentions", None)):
            self._warned_no_attentions = True
            impl = getattr(getattr(self.model, "config", None),
                           "_attn_implementation", None)
            logger.warning(
                "FeatureExtractor.step: the model outputs carry no attention "
                "weights (attention implementation: %s), so every attention "
                "feature will be missing. Call the model with "
                "output_attentions=True under eager attention, or set "
                "ExtractionConfig(attention_probe=True).", impl)

        metrics = self.collector.collect_step(
            loss=loss,
            model=self.model,
            optimizer=optimizer,
            outputs=outputs,
            labels=labels,
            attention_mask=attention_mask,
            input_ids=input_ids,
            batch_idx=batch_idx if batch_idx is not None else self.collector.batch_counter,
            epoch=epoch if epoch is not None else self._epoch_counter,
            step_time=step_time,
            attention_probe=probe,
        )
        if probe is not None and self._last_step_time is not None:
            # Keep the probe's own run time out of the next measured step.
            self._last_step_time = time.perf_counter()

        if self.record_per_step:
            self.step_history.append(metrics)

        return metrics

    def _attention_probe(self,
                         input_ids: Optional[torch.Tensor],
                         attention_mask: Optional[torch.Tensor],
                         labels: Optional[torch.Tensor],
                         ) -> Optional[dict[str, Any]]:
        """Run one small no-grad forward that returns attention weights.

        Uses the first ``attention_probe_batch_size`` rows of the step's
        batch, cut to ``attention_probe_max_seq_len`` tokens. Eager
        attention is switched on for this forward only, because fused
        kernels do not return attention weights. The random-number state
        is restored afterwards so dropout in the probe does not change
        the training run.
        """
        if input_ids is None or not torch.is_tensor(input_ids) or input_ids.dim() != 2:
            return None
        rows = max(1, int(self.config.attention_probe_batch_size))
        cols = max(1, int(self.config.attention_probe_max_seq_len))
        ids = input_ids[:rows, :cols]
        mask = attention_mask[:rows, :cols] if torch.is_tensor(attention_mask) else None
        probe_labels = None
        if torch.is_tensor(labels):
            probe_labels = labels[:rows, :cols] if labels.dim() == 2 else labels[:rows]

        model = self.model
        cfg = getattr(model, "config", None)
        previous = getattr(cfg, "_attn_implementation", None) if cfg is not None else None
        switched = False
        if previous not in (None, "eager") and hasattr(model, "set_attn_implementation"):
            try:
                model.set_attn_implementation("eager")
                switched = True
            except Exception:  # pragma: no cover - model-specific
                logger.debug("attention probe: could not switch to eager attention")

        devices = []
        try:
            device = next(model.parameters()).device
            if device.type == "cuda":
                devices = [device]
        except StopIteration:
            pass

        try:
            with torch.random.fork_rng(devices=devices), torch.no_grad():
                kwargs: dict[str, Any] = {"input_ids": ids,
                                          "output_attentions": True,
                                          "output_hidden_states": True}
                if mask is not None:
                    kwargs["attention_mask"] = mask
                out = model(**kwargs)
        except Exception:
            logger.exception("attention probe forward failed; skipping this step")
            return None
        finally:
            if switched:
                try:
                    model.set_attn_implementation(previous)
                except Exception:  # pragma: no cover
                    logger.exception("attention probe: could not restore %s attention", previous)

        if getattr(out, "attentions", None) is None:
            return None
        return {"outputs": out, "input_ids": ids, "attention_mask": mask,
                "labels": probe_labels}

    def epoch_end(self, epoch: Optional[int] = None) -> dict[str, float]:
        """Mark the end of an epoch.

        Args:
            epoch: optional epoch index. Defaults to the extractor's
                   internal counter.

        Returns:
            The per-metric mean and variance of the epoch's steps.
        """
        if self._closed:
            raise RuntimeError("FeatureExtractor.epoch_end called after finalize()")
        idx = self._epoch_counter if epoch is None else int(epoch)
        summary = self.collector.finalize_epoch(idx)
        self._epoch_counter = idx + 1
        return summary

    def capture_gradients(self) -> None:
        """Read the current gradients for the next :meth:`step` call.

        Use this when the training loop clears gradients before
        :meth:`step` runs.
        """
        if self._closed:
            raise RuntimeError("FeatureExtractor.capture_gradients called after finalize()")
        self.collector.capture_gradients(self.model)

    def update_validation_calibration(self,
                                      logits: torch.Tensor,
                                      labels: torch.Tensor,
                                      attention_mask: Optional[torch.Tensor] = None) -> None:
        """Add one validation batch to the calibration error of the current validation pass.

        Call this for every validation batch, then :meth:`record_validation`.
        The expected calibration error over those batches is recorded as
        the checkpoint's ``ece``. Causal-LM logits are compared with the
        labels shifted by one position.
        """
        if self._closed:
            raise RuntimeError("FeatureExtractor.update_validation_calibration called after finalize()")
        self.collector.update_calibration(logits, labels, attention_mask)

    def record_validation(self, epoch: int, metrics: dict[str, float]) -> None:
        """Record the metrics of one validation checkpoint.

        The validation features read these keys:

        * encoders: ``primary_metric`` (the task's primary metric) or,
          when absent, ``accuracy``
        * decoders: ``perplexity`` or, when absent, ``loss`` (perplexity
          is then ``exp(loss)``)
        * both: ``ece``, or the calibration error accumulated through
          :meth:`update_validation_calibration`
        """
        if self._closed:
            raise RuntimeError("FeatureExtractor.record_validation called after finalize()")
        self.collector.record_validation_metrics(int(epoch),
                                                 {k: float(v) for k, v in metrics.items()})

    def finalize(self) -> dict[str, float]:
        """Return the fixed-length feature vector of the run.

        The vector has 1,600 columns for encoders and 1,705 for decoders,
        in the order of :func:`~defaultplusplus.extraction.feature_schema.schema_columns`.
        Columns whose metric was never measured are NaN. Subsequent calls
        return the cached result.
        """
        if self.feature_vector is not None:
            return self.feature_vector

        features = build_schema_features(self.collector.step_recorder,
                                        self.collector.validation_metric_history)

        attention_keys = [k for k in features if k.startswith("attention_entropy__")]
        if attention_keys and not any(math.isfinite(features[k]) for k in attention_keys):
            logger.warning(
                "FeatureExtractor.finalize: all %d attention-entropy features "
                "are missing. The run most likely never received attention "
                "weights; see ExtractionConfig.force_eager_attention and "
                "ExtractionConfig.attention_probe.", len(attention_keys))

        self.feature_vector = features
        return features

    def to_json(self, path: str | Path) -> Path:
        """Serialize the finalized feature vector to JSON.

        Calls :meth:`finalize` if it has not been called already. Missing
        values are written as ``NaN``, which Python's ``json`` reads back.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.finalize(), indent=2, sort_keys=True))
        return path

    def reset(self) -> None:
        """Discard all collected state so the extractor can be reused."""
        self.collector.reset()
        self.collector.sublayer_capture.install()
        self.step_history.clear()
        self.feature_vector = None
        self._last_step_time = None
        self._epoch_counter = 0
        self._closed = False

    # ── Context-manager glue ──────────────────────────────────────────────
    def __enter__(self) -> "FeatureExtractor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        # Materialize the feature vector on clean exit so callers can
        # read ``self.feature_vector`` after the `with` block.
        if exc_type is None and not self._closed:
            try:
                self.finalize()
            except Exception:
                logger.exception("FeatureExtractor.finalize raised during __exit__")
        self._closed = True
        # Always tear down the sublayer hooks so the model is left clean.
        try:
            self.collector.sublayer_capture.remove()
        except Exception:  # pragma: no cover - defensive
            logger.exception("FeatureExtractor: sublayer_capture.remove() failed")
        return False  # do not suppress exceptions

    # ── Convenience accessors ─────────────────────────────────────────────
    @property
    def epoch_metrics_history(self) -> list[dict[str, float]]:
        """Per-epoch summaries the collector has produced so far."""
        return list(self.collector.epoch_metrics_history)

    @property
    def feature_names(self) -> list[str]:
        """The feature column names that :meth:`finalize` returns."""
        return list(self.collector.feature_names)
