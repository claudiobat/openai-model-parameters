"""Add "OpenAI ChatGPT (con parametri avanzati)" to Settings -> Language Model.

Core pieces this module depends on (Cheshire Cat 1.9.2), to re-check after any
core upgrade:
- hook `factory_allowed_llms` (`cat/mad_hatter/core_plugin/hooks/factory.py`);
- `LLMSettings.get_llm_from_config` (`cat/factory/llm.py`), which calls
  `cls._pyclass.default(**saved_settings)`;
- `load_language_model` (`cat/looking_glass/cheshire_cat.py`), which on any
  instantiation error logs only "Error during LLM instantiation" and silently
  falls back to the default model. That is why this module logs the reason
  itself before re-raising.
"""

from enum import Enum
from typing import Type

import httpx
from langchain_openai import ChatOpenAI
from pydantic import ConfigDict, Field

from cat.factory.llm import LLMSettings
from cat.log import log
from cat.mad_hatter.decorators import hook

try:
    from .chat_openai_kwargs import build_chat_openai_kwargs, describe_parameters
except ImportError:
    from chat_openai_kwargs import build_chat_openai_kwargs, describe_parameters


# str + Enum: the admin panel renders Enum fields as drop-down menus (the core
# does the same in `cat/factory/embedder.py`) and the saved value is the plain
# string. Keep the values aligned with chat_openai_kwargs.py.
class ReasoningEffort(str, Enum):
    DEFAULT = "default"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Verbosity(str, Enum):
    DEFAULT = "default"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ChatOpenAIWithParameters:
    """Model factory used as `_pyclass`: calling it returns a plain ChatOpenAI.

    It must be a class, not a function: pydantic wraps a class assigned to the
    private attribute `_pyclass` in a ModelPrivateAttr, and the core reads it
    as `cls._pyclass.default`. A function is not wrapped and that call fails.
    """

    def __new__(cls, **settings) -> ChatOpenAI:
        try:
            kwargs = build_chat_openai_kwargs(settings)
            summary = describe_parameters(settings)
        except ValueError as error:
            # The message names only the field, never the settings (API key).
            log.error(f"OpenAI Model Parameters: invalid setting: {error}")
            raise
        if "timeout" in kwargs:
            kwargs["timeout"] = _request_timeout(kwargs["timeout"])
        log.info(f"OpenAI Model Parameters: creating ChatOpenAI ({summary})")
        return ChatOpenAI(**kwargs)


# The OpenAI library default is httpx.Timeout(600, connect=5)
# (openai/_constants.py, DEFAULT_TIMEOUT; openai 1.39.0 in the Cat image).
# A plain number would set the connect timeout too: with 600 an unreachable
# OpenAI would hang 10 minutes per attempt instead of 5 seconds. So the panel
# value sets read/write/pool, and connect stays at the library's 5 seconds.
# httpx is a dependency of the openai library, so it is always installed.
LIBRARY_CONNECT_TIMEOUT = 5.0


def _request_timeout(seconds: float) -> httpx.Timeout:
    return httpx.Timeout(seconds, connect=min(LIBRARY_CONNECT_TIMEOUT, seconds))


# The class name is stored by the Cat as the selected model: renaming it breaks
# existing installations.
class LLMOpenAIChatWithParametersConfig(LLMSettings):
    # Same field names as the core "OpenAI ChatGPT" (LLMOpenAIChatConfig), so
    # they go to ChatOpenAI unchanged.
    openai_api_key: str
    model_name: str = "gpt-5-mini"
    temperature: float = Field(
        default=1.0,
        description="GPT-5 models accept only 1.",
    )
    streaming: bool = True

    reasoning_effort: ReasoningEffort = Field(
        default=ReasoningEffort.DEFAULT,
        title="Reasoning effort",
        description="'default' sends nothing: the model uses its own default (medium for GPT-5). Only for reasoning models.",
    )
    verbosity: Verbosity = Field(
        default=Verbosity.DEFAULT,
        title="Verbosity",
        description="Length of the answer. 'default' sends nothing. Only for GPT-5 models.",
    )
    # Pre-filled with the OpenAI library defaults (openai 1.39.0 in the Cat
    # image: 600 s, 2 retries), so the request behaves as with the built-in
    # model. A field cleared in the panel is not sent, which also means the
    # library default.
    request_timeout: float = Field(
        default=600.0,
        title="Request timeout (seconds)",
        description="How long to wait for an answer. Library default: 600. Not below 30.",
    )
    max_retries: int = Field(
        default=2,
        title="Retries",
        description="How many times a failed request is retried. Library default: 2.",
    )

    _pyclass: Type = ChatOpenAIWithParameters

    model_config = ConfigDict(
        json_schema_extra={
            "humanReadableName": "OpenAI ChatGPT (con parametri avanzati)",
            "description": "OpenAI chat model with reasoning effort, verbosity, timeout and retries. "
            "Before deactivating the OpenAI Model Parameters plugin, switch back to \"OpenAI ChatGPT\": "
            "otherwise the Cat silently falls back to a model that does not answer.",
            "link": "https://platform.openai.com/docs/models",
        }
    )


@hook
def factory_allowed_llms(allowed, cat):
    if LLMOpenAIChatWithParametersConfig not in allowed:
        allowed.append(LLMOpenAIChatWithParametersConfig)
    return allowed
