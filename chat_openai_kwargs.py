"""Turn the saved model settings into `ChatOpenAI` keyword arguments.

Pure logic, imports nothing from `cat` or `langchain`, so it is tested without
the Cat (see `.tests/`).

Why the settings need rework: Cheshire Cat 1.9.2 stores the payload of
*Settings -> Language Model* as is, without validating it against the config
class (`cat/routes/llm.py`, `upsert_llm_setting`), and later calls the model
factory with every saved field (`cat/factory/llm.py`, `get_llm_from_config`).
So values may be missing, empty strings or strings instead of numbers, and the
plugin-only fields must be removed before reaching `ChatOpenAI`.

Rule: a field left on its default is not sent, so the request is exactly the
one the built-in "OpenAI ChatGPT" model would send.

Error messages never include the settings themselves: they hold the API key.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any, Mapping, Optional

DEFAULT = "default"

REASONING_EFFORT_VALUES = (DEFAULT, "minimal", "low", "medium", "high")
VERBOSITY_VALUES = (DEFAULT, "low", "medium", "high")

# Limits for the numeric fields. A shorter timeout cuts off answers that need
# reasoning, and each cut-off request is retried, so the chatbot gets slower,
# not faster. Many retries turn an OpenAI outage into requests that hang for a
# very long time. Keep in sync with the Field limits in openai_model_parameters.py.
MIN_REQUEST_TIMEOUT = 30
MAX_RETRIES = 10

# Fields the plugin adds on top of the built-in model. They never reach
# ChatOpenAI under these names.
PLUGIN_FIELDS = ("reasoning_effort", "verbosity", "request_timeout", "max_retries")


def build_chat_openai_kwargs(settings: Mapping[str, Any]) -> dict:
    """Return the keyword arguments for `ChatOpenAI` from the saved settings.

    - reasoning effort and verbosity go inside `extra_body`: the OpenAI library
      in the Cat image is too old to accept them as direct arguments, while it
      forwards `extra_body` unchecked. Passing `extra_body` as a plain argument
      is what was verified in production on 2026-11-30: an older
      `langchain_openai` moves it into `model_kwargs`, a newer one has it as a
      native field.
    - request timeout and retries are native `ChatOpenAI` arguments
      (`timeout`, `max_retries`).
    - every other field is passed through unchanged, as the core does for the
      built-in model.

    Raises ValueError when a plugin field holds a value that is not allowed.
    """
    kwargs = {key: value for key, value in settings.items() if key not in PLUGIN_FIELDS}

    extra = {}
    effort = _choice(settings, "reasoning_effort", REASONING_EFFORT_VALUES)
    if effort != DEFAULT:
        extra["reasoning_effort"] = effort
    verbosity = _choice(settings, "verbosity", VERBOSITY_VALUES)
    if verbosity != DEFAULT:
        extra["verbosity"] = verbosity

    if extra:
        existing = kwargs.get("extra_body")
        if existing is None:
            merged = {}
        elif isinstance(existing, Mapping):
            merged = dict(existing)
        else:
            raise ValueError("extra_body must be an object")
        merged.update(extra)
        kwargs["extra_body"] = merged

    timeout = _optional_number(settings, "request_timeout")
    if timeout is not None:
        if timeout < MIN_REQUEST_TIMEOUT:
            raise ValueError(f"request_timeout must be at least {MIN_REQUEST_TIMEOUT} seconds")
        kwargs["timeout"] = timeout

    retries = _optional_number(settings, "max_retries")
    if retries is not None:
        # _optional_number returns only finite numbers, so int() cannot fail.
        if not 0 <= retries <= MAX_RETRIES or retries != int(retries):
            raise ValueError(f"max_retries must be an integer between 0 and {MAX_RETRIES}")
        kwargs["max_retries"] = int(retries)

    return kwargs


def describe_parameters(settings: Mapping[str, Any]) -> str:
    """One-line summary of the non-secret parameters, for the Cat log."""
    kwargs = build_chat_openai_kwargs(settings)
    extra = kwargs.get("extra_body") or {}
    parts = [
        f"model={kwargs.get('model_name', '?')}",
        f"reasoning_effort={extra.get('reasoning_effort', DEFAULT)}",
        f"verbosity={extra.get('verbosity', DEFAULT)}",
        f"timeout={kwargs.get('timeout', DEFAULT)}",
        f"max_retries={kwargs.get('max_retries', DEFAULT)}",
    ]
    return ", ".join(parts)


def _choice(settings: Mapping[str, Any], name: str, allowed: tuple) -> str:
    value = settings.get(name)
    if isinstance(value, Enum):
        value = value.value
    if value is None:
        return DEFAULT
    if not isinstance(value, str):
        raise ValueError(f"{name} must be one of {', '.join(allowed)}")
    value = value.strip().lower()
    if value == "":
        return DEFAULT
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)}; got {value!r}")
    return value


def _optional_number(settings: Mapping[str, Any], name: str) -> Optional[float]:
    """None and empty string mean "not set". Numeric strings are accepted
    because the core does not convert the saved payload. NaN and infinity are
    rejected: float() accepts "nan" and "inf", and they slip past ordinary
    comparisons (nan < 30 is False)."""
    value = settings.get(name)
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    if isinstance(value, str):
        text = value.strip()
        if text == "":
            return None
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{name} must be a number") from None
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value
