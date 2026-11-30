# OpenAI Model Parameters

A Cheshire Cat AI plugin that adds an **"OpenAI ChatGPT (con parametri avanzati)"** language model to the admin panel. It works like the built-in "OpenAI ChatGPT" model and also exposes four request parameters that the panel does not offer: reasoning effort, verbosity, request timeout and retries.

## Why

Reasoning models such as `gpt-5-mini` spend time "thinking" before every answer. On a first-level help-desk chatbot, lowering the reasoning effort from the default `medium` to `low` cut the median response time from 9.7 to 4.3 seconds in tests on 2026-11-30.

The built-in model configuration has no field for it. The value can be forced through the API as a hidden field, but the admin panel neither shows it nor keeps it: saving the model settings from the panel silently deletes it. This plugin makes these parameters regular, visible fields.

## Parameters

The defaults reproduce the behaviour of the built-in model: selecting this model changes nothing until a value is modified.

| Field | Default | Values | Notes |
| --- | --- | --- | --- |
| OpenAI API key | — (required) | text | As in the built-in model |
| Model | `gpt-5-mini` | text | As in the built-in model |
| Temperature | `1` | number | GPT-5 models accept only `1` |
| Streaming | on | on/off | Affects only WebSocket clients (the admin chat); clients using HTTP `/message` receive the full answer either way |
| Reasoning effort | `default` | `default`, `minimal`, `low`, `medium`, `high` | `default` sends nothing and the model uses its own default (`medium` for GPT-5) |
| Verbosity | `default` | `default`, `low`, `medium`, `high` | Length of the answer. `default` sends nothing |
| Request timeout | `600` | seconds, > 0 | How long to wait for an answer from OpenAI. `600` is the OpenAI library default. Not below 30. The connection timeout stays at the library's 5 seconds |
| Retries | `2` | integer ≥ 0 | How many times a failed request is retried. `2` is the OpenAI library default |

Request timeout and retries are pre-filled with the defaults of the OpenAI library in the Cat image, so the request behaves as with the built-in model. A cleared field is not sent and the library default applies.

An invalid value (for example a negative number of retries) stops the model from loading: the Cat log shows `OpenAI Model Parameters: invalid setting: ...` followed by `Error during LLM instantiation`, and the Cat falls back to its default model.

Reasoning effort and verbosity are sent inside `extra_body`, so they reach OpenAI even when the OpenAI library installed in the Cat image is too old to know them.

Use reasoning effort and verbosity only with models that support them (GPT-5 family and other reasoning models). With other models leave them on `default`.

## Requirements

| Component | Requirement |
| --- | --- |
| Cheshire Cat AI | `1.9.2`, on the `1.x` line |
| Python packages | none beyond the core (`langchain_openai` is part of it) |

Tested on Cheshire Cat AI 1.9.2 with `langchain-openai` 0.1.7, `openai` 1.39.0, `pydantic` 2.4.2 and Python 3.10.

## Installation

1. Copy the `openai-model-parameters` folder into the Cheshire Cat plugins directory, or build the ZIP with `python .tools/package-plugin.py` and upload `dist/openai_model_parameters.zip` from the admin panel. Do not rename the ZIP: Cheshire Cat AI derives the plugin id from the file name, so a different name installs a second copy instead of replacing the existing one.
2. Activate **OpenAI Model Parameters** from the plugins list. Nothing changes yet.
3. In *Settings → Language Model* choose **OpenAI ChatGPT (con parametri avanzati)**, enter the OpenAI key, set the parameters and save.
4. Send a test message and check that it is answered.
5. Check the Cat log. Every time the model is loaded the plugin writes one line with the values in use (never the API key):

   ```text
   OpenAI Model Parameters: creating ChatOpenAI (model=gpt-5-mini, reasoning_effort=low, verbosity=default, timeout=600, max_retries=2)
   ```

   `Error during LLM instantiation` in the log means the model did not load and the Cat is using its default model. To measure response times, read the log with timestamps (`docker logs -t` or `kubectl logs --timestamps`) and compare the `UserMessage` and `AgentOutput` lines.

## Important

- **Before deactivating or uninstalling the plugin, switch the language model back to "OpenAI ChatGPT".** If the selected model belongs to a plugin that is no longer active, Cheshire Cat AI silently falls back to a default model that does not really answer, and the chatbot appears broken without an obvious error.
- A value that OpenAI rejects makes every message fail. After any change, send a test message; if it fails, restore the previous value from the panel.
- After a Cheshire Cat AI upgrade, check that the model still loads: the plugin relies on how the core builds language models.

## Development

| Path | Content |
| --- | --- |
| `openai_model_parameters.py` | Model configuration shown in the panel, `factory_allowed_llms` hook, model creation |
| `chat_openai_kwargs.py` | Pure logic that turns the saved settings into `ChatOpenAI` arguments; imports nothing from the Cat |
| `.tests/` | Unit tests. Run `pytest` from the plugin folder; no Cat needed |
| `.tools/package-plugin.py` | Builds `dist/openai_model_parameters.zip` for the admin panel |

Tests and tools live in hidden folders because the Cat imports every `.py` file in a plugin folder except those inside hidden folders.

## License

GNU General Public License v3.0. See `LICENSE`.
