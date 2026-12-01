"""One place for the KV-cache argument name used by HuggingFace models.

The helpers pass the KV cache as ``cache`` when the model's forward
accepts that argument, and as ``past_key_values`` otherwise. They read
the cache from the output field ``cache`` when it is set, and from
``past_key_values`` otherwise, so the cache operators and cache metrics
work with either name.
"""
from __future__ import annotations

import inspect
from typing import Any, Callable, Optional

NEW_NAME = "cache"
OLD_NAME = "past_key_values"


def _forward_params(fn: Callable[..., Any]) -> Optional[set[str]]:
    # For a module, read the class's ``forward``. Fault injectors replace
    # the instance's ``forward`` with a ``(*args, **kwargs)`` wrapper,
    # which would hide the real argument names.
    if hasattr(fn, "forward") and not inspect.isfunction(fn) and not inspect.ismethod(fn):
        target = getattr(type(fn), "forward", None) or fn.forward
    else:
        target = inspect.unwrap(fn) if callable(fn) else fn
    try:
        return set(inspect.signature(target).parameters)
    except (TypeError, ValueError):
        return None


def cache_kwarg_name(model_or_forward: Callable[..., Any]) -> str:
    """Return ``"cache"`` when the forward accepts it, else ``"past_key_values"``."""
    params = _forward_params(model_or_forward)
    if params is not None and NEW_NAME in params:
        return NEW_NAME
    return OLD_NAME


def accepts_cache(model_or_forward: Callable[..., Any]) -> Optional[bool]:
    """Whether the forward takes a cache argument under either name.

    Returns ``None`` when the signature cannot be read.
    """
    params = _forward_params(model_or_forward)
    if params is None:
        return None
    return NEW_NAME in params or OLD_NAME in params


def output_cache(outputs: Any) -> Any:
    """Return the cache object from model outputs, or ``None``.

    Reads ``cache`` first and falls back to ``past_key_values``.
    """
    if outputs is None:
        return None
    if isinstance(outputs, dict):
        cache = outputs.get(NEW_NAME)
        return cache if cache is not None else outputs.get(OLD_NAME)
    cache = getattr(outputs, NEW_NAME, None)
    if cache is not None:
        return cache
    return getattr(outputs, OLD_NAME, None)
