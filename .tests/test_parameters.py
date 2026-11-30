"""Unit tests for chat_openai_kwargs: saved settings -> ChatOpenAI arguments.

No Cat and no langchain needed. Run from the plugin folder with `pytest`.
"""

import pytest

from chat_openai_kwargs import (
    PLUGIN_FIELDS,
    REASONING_EFFORT_VALUES,
    VERBOSITY_VALUES,
    build_chat_openai_kwargs,
    describe_parameters,
)

# Fake value, recognisable in assertions. Never a real key.
FAKE_KEY = "sk-test-NOT-A-REAL-KEY-0000"

BASE = {
    "openai_api_key": FAKE_KEY,
    "model_name": "gpt-5-mini",
    "temperature": 1.0,
    "streaming": True,
}

# What the admin panel saves when nothing is changed.
PANEL_DEFAULTS = {
    **BASE,
    "reasoning_effort": "default",
    "verbosity": "default",
    "request_timeout": None,
    "max_retries": None,
}


# --- "default" sends nothing ------------------------------------------------

def test_panel_defaults_produce_the_builtin_request():
    assert build_chat_openai_kwargs(PANEL_DEFAULTS) == BASE


def test_missing_plugin_fields_produce_the_builtin_request():
    assert build_chat_openai_kwargs(BASE) == BASE


@pytest.mark.parametrize("empty", [None, "", "   "])
def test_empty_values_send_nothing(empty):
    settings = {**BASE, **{field: empty for field in PLUGIN_FIELDS}}
    assert build_chat_openai_kwargs(settings) == BASE


def test_plugin_fields_never_reach_chat_openai():
    settings = {
        **BASE,
        "reasoning_effort": "low",
        "verbosity": "low",
        "request_timeout": 60,
        "max_retries": 3,
    }
    kwargs = build_chat_openai_kwargs(settings)
    assert "reasoning_effort" not in kwargs
    assert "verbosity" not in kwargs
    assert "request_timeout" not in kwargs


def test_input_is_not_modified():
    settings = {**PANEL_DEFAULTS, "reasoning_effort": "low"}
    snapshot = dict(settings)
    build_chat_openai_kwargs(settings)
    assert settings == snapshot


def test_other_fields_pass_through_unchanged():
    settings = {**BASE, "max_tokens": 500, "openai_api_base": "http://example.invalid"}
    kwargs = build_chat_openai_kwargs(settings)
    assert kwargs["max_tokens"] == 500
    assert kwargs["openai_api_base"] == "http://example.invalid"


# --- reasoning effort and verbosity go in extra_body ------------------------

@pytest.mark.parametrize("effort", [v for v in REASONING_EFFORT_VALUES if v != "default"])
def test_each_reasoning_effort_goes_in_extra_body(effort):
    kwargs = build_chat_openai_kwargs({**PANEL_DEFAULTS, "reasoning_effort": effort})
    assert kwargs["extra_body"] == {"reasoning_effort": effort}
    assert "model_kwargs" not in kwargs


@pytest.mark.parametrize("verbosity", [v for v in VERBOSITY_VALUES if v != "default"])
def test_each_verbosity_goes_in_extra_body(verbosity):
    kwargs = build_chat_openai_kwargs({**PANEL_DEFAULTS, "verbosity": verbosity})
    assert kwargs["extra_body"] == {"verbosity": verbosity}


def test_both_in_the_same_extra_body():
    kwargs = build_chat_openai_kwargs(
        {**PANEL_DEFAULTS, "reasoning_effort": "low", "verbosity": "high"}
    )
    assert kwargs["extra_body"] == {"reasoning_effort": "low", "verbosity": "high"}


def test_choice_is_case_and_space_insensitive():
    kwargs = build_chat_openai_kwargs({**PANEL_DEFAULTS, "reasoning_effort": " LOW "})
    assert kwargs["extra_body"] == {"reasoning_effort": "low"}


def test_existing_extra_body_is_kept_and_merged():
    settings = {**PANEL_DEFAULTS, "extra_body": {"other": 1}, "reasoning_effort": "low"}
    kwargs = build_chat_openai_kwargs(settings)
    assert kwargs["extra_body"] == {"other": 1, "reasoning_effort": "low"}
    assert settings["extra_body"] == {"other": 1}


def test_plugin_fields_override_a_stale_extra_body():
    settings = {
        **PANEL_DEFAULTS,
        "extra_body": {"reasoning_effort": "high"},
        "reasoning_effort": "low",
    }
    assert build_chat_openai_kwargs(settings)["extra_body"] == {"reasoning_effort": "low"}


def test_enum_members_are_accepted():
    from enum import Enum

    class Effort(str, Enum):
        LOW = "low"

    kwargs = build_chat_openai_kwargs({**PANEL_DEFAULTS, "reasoning_effort": Effort.LOW})
    assert kwargs["extra_body"] == {"reasoning_effort": "low"}


# --- timeout and retries are native arguments -------------------------------

@pytest.mark.parametrize("value, expected", [(60, 60), (45.5, 45.5), ("90", 90.0), (" 30 ", 30.0)])
def test_timeout_set(value, expected):
    kwargs = build_chat_openai_kwargs({**PANEL_DEFAULTS, "request_timeout": value})
    assert kwargs["timeout"] == expected


@pytest.mark.parametrize("value, expected", [(0, 0), (3, 3), ("2", 2), (4.0, 4)])
def test_retries_set(value, expected):
    kwargs = build_chat_openai_kwargs({**PANEL_DEFAULTS, "max_retries": value})
    assert kwargs["max_retries"] == expected
    assert isinstance(kwargs["max_retries"], int)


# --- invalid values ----------------------------------------------------------

@pytest.mark.parametrize(
    "field, value",
    [
        ("reasoning_effort", "ultra"),
        ("reasoning_effort", 3),
        ("verbosity", "minimal"),  # minimal exists only for reasoning effort
        ("verbosity", ["low"]),
        ("request_timeout", 0),
        ("request_timeout", -5),
        ("request_timeout", "abc"),
        ("request_timeout", True),
        ("max_retries", -1),
        ("max_retries", 1.5),
        ("max_retries", "two"),
        ("max_retries", False),
        ("extra_body", "not an object"),
    ],
)
def test_invalid_values_raise(field, value):
    settings = {**PANEL_DEFAULTS, "reasoning_effort": "low", field: value}
    with pytest.raises(ValueError) as error:
        build_chat_openai_kwargs(settings)
    assert FAKE_KEY not in str(error.value)


# --- log summary ---------------------------------------------------------------

def test_describe_defaults():
    assert describe_parameters(PANEL_DEFAULTS) == (
        "model=gpt-5-mini, reasoning_effort=default, verbosity=default, "
        "timeout=default, max_retries=default"
    )


def test_describe_values_and_no_key():
    text = describe_parameters(
        {
            **PANEL_DEFAULTS,
            "reasoning_effort": "low",
            "verbosity": "medium",
            "request_timeout": 60,
            "max_retries": 1,
        }
    )
    assert text == (
        "model=gpt-5-mini, reasoning_effort=low, verbosity=medium, "
        "timeout=60, max_retries=1"
    )
    assert FAKE_KEY not in text
