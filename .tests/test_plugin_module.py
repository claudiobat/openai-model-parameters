"""Tests for openai_model_parameters.py with `cat` and `langchain_openai` stubbed.

The stubs reproduce only what the module uses from Cheshire Cat 1.9.2:
- `LLMSettings.get_llm_from_config`, which calls `cls._pyclass.default(**config)`
  (cat/factory/llm.py);
- `log.info` / `log.error`;
- the `hook` decorator.
They check the wiring (schema shown in the panel, factory, hook, log lines), not
the real ChatOpenAI: that is verified on a local Cat (step 3 of the plan).
"""

import importlib
import sys
import types

import pydantic
import pytest

FAKE_KEY = "sk-test-NOT-A-REAL-KEY-0000"

# Saved settings equivalent to the built-in model: plugin fields on "default"
# and the OpenAI library defaults for timeout and retries.
SAVED = {
    "openai_api_key": FAKE_KEY,
    "model_name": "gpt-5-mini",
    "temperature": 1.0,
    "streaming": True,
    "reasoning_effort": "default",
    "verbosity": "default",
    "request_timeout": 600.0,
    "max_retries": 2,
}


class FakeChatOpenAI:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeTimeout:
    """Stand-in for httpx.Timeout(timeout, connect=...)."""

    def __init__(self, timeout, *, connect):
        self.timeout = timeout
        self.connect = connect

    def __eq__(self, other):
        return (self.timeout, self.connect) == (other.timeout, other.connect)


@pytest.fixture
def plugin(monkeypatch):
    """Import openai_model_parameters with stubbed dependencies."""

    class LLMSettings(pydantic.BaseModel):
        # Same shape as the core class.
        _pyclass: type = None
        model_config = pydantic.ConfigDict(protected_namespaces=())

        @classmethod
        def get_llm_from_config(cls, config):
            return cls._pyclass.default(**config)

    logged = []
    fake_log = types.SimpleNamespace(
        info=lambda msg: logged.append(("info", msg)),
        error=lambda msg: logged.append(("error", msg)),
    )

    stubs = {
        "cat": {},
        "cat.factory": {},
        "cat.factory.llm": {"LLMSettings": LLMSettings},
        "cat.log": {"log": fake_log},
        "cat.mad_hatter": {},
        "cat.mad_hatter.decorators": {"hook": lambda func: func},
        "langchain_openai": {"ChatOpenAI": FakeChatOpenAI},
        "httpx": {"Timeout": FakeTimeout},
    }
    for name, attributes in stubs.items():
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "openai_model_parameters", raising=False)

    module = importlib.import_module("openai_model_parameters")
    module.logged = logged
    yield module
    sys.modules.pop("openai_model_parameters", None)


# --- panel ---------------------------------------------------------------------

def test_hook_adds_the_model_once(plugin):
    other = object()
    allowed = plugin.factory_allowed_llms([other], None)
    allowed = plugin.factory_allowed_llms(allowed, None)
    assert allowed == [other, plugin.LLMOpenAIChatWithParametersConfig]


def test_class_name_is_stable(plugin):
    # The Cat stores this name as the selected model: renaming breaks installs.
    assert plugin.LLMOpenAIChatWithParametersConfig.__name__ == "LLMOpenAIChatWithParametersConfig"


def test_schema_shown_in_the_panel(plugin):
    schema = plugin.LLMOpenAIChatWithParametersConfig.model_json_schema()
    assert schema["humanReadableName"] == "OpenAI ChatGPT (con parametri avanzati)"
    assert schema["required"] == ["openai_api_key"]
    props = schema["properties"]
    assert props["model_name"]["default"] == "gpt-5-mini"
    assert props["temperature"]["default"] == 1.0
    assert props["streaming"]["default"] is True
    # Recommended values for the help-desk chatbot (maintainer's choice).
    assert props["reasoning_effort"]["default"] == "low"
    assert props["verbosity"]["default"] == "default"
    assert props["request_timeout"]["default"] == 120.0
    assert props["request_timeout"]["type"] == "number"
    assert props["max_retries"]["default"] == 2
    assert props["max_retries"]["type"] == "integer"
    # Limits shown to the panel, same as those enforced in chat_openai_kwargs.
    assert props["request_timeout"]["minimum"] == 30
    assert props["max_retries"]["minimum"] == 0
    assert props["max_retries"]["maximum"] == 10


def test_menus_match_the_allowed_values(plugin):
    from chat_openai_kwargs import REASONING_EFFORT_VALUES, VERBOSITY_VALUES

    defs = plugin.LLMOpenAIChatWithParametersConfig.model_json_schema()["$defs"]
    assert tuple(defs["ReasoningEffort"]["enum"]) == REASONING_EFFORT_VALUES
    assert tuple(defs["Verbosity"]["enum"]) == VERBOSITY_VALUES


def test_same_field_names_as_the_builtin_model(plugin):
    fields = plugin.LLMOpenAIChatWithParametersConfig.model_fields
    for name in ("openai_api_key", "model_name", "temperature", "streaming"):
        assert name in fields


# --- model creation as the core does it --------------------------------------------

def test_panel_defaults(plugin):
    """What the panel pre-fills, saved as is with only the key added."""
    config = plugin.LLMOpenAIChatWithParametersConfig
    props = config.model_json_schema()["properties"]
    saved = {name: spec["default"] for name, spec in props.items() if "default" in spec}
    saved["openai_api_key"] = FAKE_KEY
    llm = config.get_llm_from_config(saved)
    assert llm.kwargs == {
        "openai_api_key": FAKE_KEY,
        "model_name": "gpt-5-mini",
        "temperature": 1.0,
        "streaming": True,
        "extra_body": {"reasoning_effort": "low"},
        "timeout": FakeTimeout(120.0, connect=5.0),
        "max_retries": 2,
    }


def test_core_call_equivalent_to_the_builtin_model(plugin):
    llm = plugin.LLMOpenAIChatWithParametersConfig.get_llm_from_config(dict(SAVED))
    assert isinstance(llm, FakeChatOpenAI)
    assert llm.kwargs == {
        "openai_api_key": FAKE_KEY,
        "model_name": "gpt-5-mini",
        "temperature": 1.0,
        "streaming": True,
        # Same as httpx.Timeout(600, connect=5), the openai library default.
        "timeout": FakeTimeout(600.0, connect=5.0),
        "max_retries": 2,
    }


def test_cleared_fields_send_nothing(plugin):
    saved = {**SAVED, "request_timeout": None, "max_retries": ""}
    llm = plugin.LLMOpenAIChatWithParametersConfig.get_llm_from_config(saved)
    assert "timeout" not in llm.kwargs
    assert "max_retries" not in llm.kwargs


def test_timeout_keeps_the_library_connect_timeout(plugin):
    llm = plugin.LLMOpenAIChatWithParametersConfig.get_llm_from_config(
        {**SAVED, "request_timeout": 60}
    )
    assert llm.kwargs["timeout"] == FakeTimeout(60, connect=5.0)


@pytest.mark.parametrize("value", ["inf", "nan", 5, 1000])
def test_out_of_range_numbers_log_our_message(plugin, value):
    # "inf" used to raise OverflowError, which skipped the plugin's log line.
    field = "max_retries" if value == 1000 else "request_timeout"
    with pytest.raises(ValueError):
        plugin.LLMOpenAIChatWithParametersConfig.get_llm_from_config({**SAVED, field: value})
    assert len(plugin.logged) == 1
    level, message = plugin.logged[0]
    assert level == "error"
    assert message.startswith("OpenAI Model Parameters: invalid setting: " + field)
    assert FAKE_KEY not in message


def test_core_call_with_values(plugin):
    saved = {
        **SAVED,
        "reasoning_effort": "low",
        "verbosity": "low",
        "request_timeout": 60,
        "max_retries": 1,
    }
    llm = plugin.LLMOpenAIChatWithParametersConfig.get_llm_from_config(saved)
    assert llm.kwargs["extra_body"] == {"reasoning_effort": "low", "verbosity": "low"}
    assert llm.kwargs["timeout"] == FakeTimeout(60, connect=5.0)
    assert llm.kwargs["max_retries"] == 1


def test_info_log_has_parameters_and_no_key(plugin):
    plugin.LLMOpenAIChatWithParametersConfig.get_llm_from_config(
        {**SAVED, "reasoning_effort": "low"}
    )
    assert plugin.logged == [
        (
            "info",
            "OpenAI Model Parameters: creating ChatOpenAI (model=gpt-5-mini, "
            "reasoning_effort=low, verbosity=default, timeout=600.0, max_retries=2)",
        )
    ]


def test_invalid_value_logs_the_field_raises_and_hides_the_key(plugin):
    with pytest.raises(ValueError) as error:
        plugin.LLMOpenAIChatWithParametersConfig.get_llm_from_config(
            {**SAVED, "max_retries": -1}
        )
    assert FAKE_KEY not in str(error.value)
    assert len(plugin.logged) == 1
    level, message = plugin.logged[0]
    assert level == "error"
    assert "max_retries" in message
    assert FAKE_KEY not in message
