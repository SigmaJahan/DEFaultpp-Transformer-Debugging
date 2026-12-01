"""HuggingFace ``Trainer`` callback that drives a :class:`FeatureExtractor`.

Drop the callback into the ``callbacks=`` list of any HuggingFace
``Trainer`` instance and DEFault++ feature extraction will run for the
duration of the training job. The callback records per-step metrics
through the official trainer hooks, rolls them up at every epoch
boundary, and writes the final fixed-length feature vector to disk
when training completes.

Example:

    from defaultplusplus.hf_callback import (
        DEFaultPlusCallback, DEFaultPlusTrainer,
    )

    trainer = DEFaultPlusTrainer(
        model=model, args=args, train_dataset=ds, eval_dataset=eval_ds,
        callbacks=[DEFaultPlusCallback(out_path="features.json")],
    )
    trainer.train()

``DEFaultPlusTrainer`` is a ``transformers.Trainer`` that hands each
training batch and its model outputs to the callback, and each
evaluation batch's logits for the validation calibration error. A plain
``Trainer`` works too, but it passes neither to callbacks, so the
callback then records only loss, gradient, update, timing and memory
metrics. Attention, hidden-state, logit, embedding, positional and cache
metrics need ``DEFaultPlusTrainer`` (or calls to ``capture_inputs`` /
``capture_outputs`` from your own ``compute_loss``).

Gradients are read in ``on_optimizer_step``, before the ``Trainer``
clears them.

The callback subclasses ``transformers.TrainerCallback`` and is only
imported when ``transformers`` is installed. Manual training loops
should use :class:`FeatureExtractor` directly.
"""
from __future__ import annotations

import dataclasses
import logging
import time
from pathlib import Path
from typing import Any, Optional

from .api import FeatureExtractor
from .config import ExtractionConfig

logger = logging.getLogger(__name__)


# ── Lazy base resolution ─────────────────────────────────────────────────
def _resolve_base():
    """Return ``transformers.TrainerCallback`` or raise ``ImportError``."""
    try:
        from transformers import TrainerCallback
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "DEFaultPlusCallback requires the 'transformers' package. "
            "Install it with `pip install transformers` or use "
            "`FeatureExtractor` directly in a manual training loop."
        ) from e
    return TrainerCallback


_TrainerCallback = _resolve_base()


class DEFaultPlusCallback(_TrainerCallback):
    """Drive a :class:`FeatureExtractor` from inside a HF ``Trainer``.

    Attributes:
        out_path:    optional file path. When set, the finalized feature
                     vector is written here as JSON when training ends.
        arch:        optional architecture-family hint. See
                     :class:`FeatureExtractor`.
        config:      optional :class:`ExtractionConfig`.
        capture_attention: when True (default), the callback enables
                     ``output_attentions`` on the model's HF config so
                     attention metrics are measured,
                     and lets the extractor switch an ``sdpa`` model to
                     eager attention. Set False when memory is tight.
                     The attention implementation is then left alone and
                     the attention metrics are missing.
        feature_vector: populated after the trainer's ``on_train_end``
                     hook fires. ``None`` until then.
        extractor:   the underlying :class:`FeatureExtractor` instance,
                     created lazily in :meth:`on_train_begin`.
    """

    def __init__(self,
                 out_path: Optional[str | Path] = None,
                 *,
                 arch: Optional[str] = None,
                 config: Optional[ExtractionConfig] = None,
                 capture_attention: bool = True) -> None:
        super().__init__()
        self.out_path = Path(out_path) if out_path else None
        self.arch = arch
        self.config = config
        self.capture_attention = capture_attention

        self.extractor: Optional[FeatureExtractor] = None
        self.feature_vector: Optional[dict] = None
        self._step_clock: Optional[float] = None
        self._last_inputs: Optional[dict[str, Any]] = None
        self._last_outputs: Optional[Any] = None

    # ── Lifecycle hooks ───────────────────────────────────────────────────
    def on_train_begin(self, args, state, control, **kwargs):  # noqa: D401
        model = kwargs.get("model")
        if model is None:
            logger.warning("DEFaultPlusCallback: no model in on_train_begin; "
                           "skipping feature extraction for this run.")
            return control

        config = self.config or ExtractionConfig()
        if not self.capture_attention and config.force_eager_attention:
            config = dataclasses.replace(config, force_eager_attention=False)

        # Build the extractor first: in full-capture mode it switches the
        # model to eager attention, and transformers 5.x refuses
        # ``output_attentions`` on an ``sdpa`` model.
        self.extractor = FeatureExtractor(model, arch=self.arch, config=config)

        if self.capture_attention and hasattr(model, "config") \
                and not config.attention_probe:
            try:
                model.config.output_attentions = True
            except Exception:
                logger.exception("DEFaultPlusCallback: failed to enable "
                                 "output_attentions on the model config.")
        return control

    def on_optimizer_step(self, args, state, control, **kwargs):
        if self.extractor is None:
            return control
        try:
            self.extractor.capture_gradients()
        except Exception:  # pragma: no cover
            logger.exception("DEFaultPlusCallback: gradient capture failed.")
        return control

    def on_step_begin(self, args, state, control, **kwargs):
        self._step_clock = time.perf_counter()
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self.extractor is None:
            return control

        loss = kwargs.get("loss")
        outputs = self._last_outputs
        inputs = self._last_inputs or {}
        optimizer = kwargs.get("optimizer")

        step_time = None
        if self._step_clock is not None:
            step_time = time.perf_counter() - self._step_clock
            self._step_clock = None

        try:
            self.extractor.step(
                loss=loss,
                outputs=outputs,
                input_ids=inputs.get("input_ids"),
                attention_mask=inputs.get("attention_mask"),
                labels=inputs.get("labels"),
                optimizer=optimizer,
                step_time=step_time,
                batch_idx=int(state.global_step) if hasattr(state, "global_step") else None,
                epoch=int(state.epoch) if hasattr(state, "epoch") and state.epoch is not None else None,
            )
        except Exception:  # pragma: no cover
            logger.exception("DEFaultPlusCallback: step capture failed. "
                             "The step's metrics are missing.")
        finally:
            self._last_outputs = None
            self._last_inputs = None
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        if self.extractor is None:
            return control
        epoch = int(state.epoch) if hasattr(state, "epoch") and state.epoch is not None else None
        try:
            self.extractor.epoch_end(epoch)
        except Exception:  # pragma: no cover
            logger.exception("DEFaultPlusCallback: epoch_end failed.")
        return control

    def on_evaluate(self, args, state, control, **kwargs):
        if self.extractor is None:
            return control
        metrics = kwargs.get("metrics") or {}
        clean: dict[str, float] = {}
        for k, v in metrics.items():
            if not isinstance(v, (int, float)):
                continue
            if k.startswith("eval_"):
                clean[k[len("eval_"):]] = float(v)
            elif k.startswith("test_"):
                clean[k[len("test_"):]] = float(v)
            else:
                clean[k] = float(v)
        if not clean:
            return control
        epoch = int(state.epoch) if hasattr(state, "epoch") and state.epoch is not None else 0
        try:
            self.extractor.record_validation(epoch, clean)
        except Exception:  # pragma: no cover
            logger.exception("DEFaultPlusCallback: record_validation failed.")
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if self.extractor is None:
            return control
        try:
            self.feature_vector = self.extractor.finalize()
            if self.out_path is not None:
                self.extractor.to_json(self.out_path)
                logger.info("DEFaultPlusCallback: wrote %d features to %s",
                            len(self.feature_vector), self.out_path)
        except Exception:  # pragma: no cover
            logger.exception("DEFaultPlusCallback: finalize failed.")
        return control

    # ── Hand-off helpers ──────────────────────────────────────────────────
    # The HF ``Trainer`` does not pass batch inputs or model outputs into
    # ``on_step_end``. ``DEFaultPlusTrainer`` forwards them through these
    # helpers. A custom ``compute_loss`` can call them too.
    def capture_inputs(self, inputs: dict[str, Any]) -> None:
        """Stash a reference to the current batch inputs."""
        self._last_inputs = inputs

    def capture_outputs(self, outputs: Any) -> None:
        """Stash a reference to the current model outputs."""
        self._last_outputs = outputs

    def capture_validation_batch(self, logits: Any, labels: Any,
                                 attention_mask: Any = None) -> None:
        """Add one evaluation batch to the validation calibration error."""
        if self.extractor is None or logits is None or labels is None:
            return
        try:
            self.extractor.update_validation_calibration(logits, labels, attention_mask)
        except Exception:  # pragma: no cover
            logger.exception("DEFaultPlusCallback: validation calibration update failed.")


def _build_trainer_class():
    """Return ``DEFaultPlusTrainer``, built on first use.

    ``transformers.Trainer`` pulls in ``accelerate``, so the subclass is
    only created when someone asks for it.
    """
    from transformers import Trainer

    class DEFaultPlusTrainer(Trainer):
        """``Trainer`` that forwards batches and outputs to DEFault++.

        Behaves like ``transformers.Trainer``. On every training step it
        hands the batch and the model outputs to each
        :class:`DEFaultPlusCallback` in ``callbacks``. On every evaluation
        step it hands the logits and labels to the callbacks for the
        validation calibration error.
        """

        def _defaultplus_callbacks(self) -> list:
            handler = getattr(self, "callback_handler", None)
            callbacks = getattr(handler, "callbacks", []) if handler else []
            return [cb for cb in callbacks if isinstance(cb, DEFaultPlusCallback)]

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):  # type: ignore[override]
            targets = self._defaultplus_callbacks() if model.training else []
            if not targets:
                return super().compute_loss(
                    model, inputs, return_outputs=return_outputs, **kwargs)
            # Copy before calling the parent: label smoothing pops
            # ``labels`` out of ``inputs``.
            batch = dict(inputs)
            loss, outputs = super().compute_loss(
                model, inputs, return_outputs=True, **kwargs)
            for cb in targets:
                cb.capture_inputs(batch)
                cb.capture_outputs(outputs)
            return (loss, outputs) if return_outputs else loss

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):  # type: ignore[override]
            targets = self._defaultplus_callbacks()
            labels = inputs.get("labels") if isinstance(inputs, dict) else None
            if not targets or labels is None:
                return super().prediction_step(model, inputs, prediction_loss_only,
                                               ignore_keys=ignore_keys)
            mask = inputs.get("attention_mask")
            loss, logits, out_labels = super().prediction_step(
                model, inputs, False, ignore_keys=ignore_keys)
            first = logits[0] if isinstance(logits, (tuple, list)) else logits
            for cb in targets:
                cb.capture_validation_batch(first, labels, mask)
            if prediction_loss_only:
                return (loss, None, None)
            return (loss, logits, out_labels)

    return DEFaultPlusTrainer


_TRAINER_CLASS = None


def __getattr__(name: str):
    global _TRAINER_CLASS
    if name == "DEFaultPlusTrainer":
        if _TRAINER_CLASS is None:
            _TRAINER_CLASS = _build_trainer_class()
        return _TRAINER_CLASS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["DEFaultPlusCallback", "DEFaultPlusTrainer"]
