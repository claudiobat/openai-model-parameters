# AI_BEHAVIOUR.md

Operating rules for every AI working on the `openai-model-parameters` plugin. `AGENTS.md` and `CLAUDE.md` only point here.

What the plugin is and does is in `README.md`. This file says **how** to work on it.

## Session bootstrap

Run once at the start of a session, and again only if the user asks to reload the context.

1. Read `AI_BEHAVIOUR.md` (this file).
2. Read `README.md`.
3. Reply with `Bootstrap completed` and the list of files read.
4. If the user has not stated the task, ask what they want to do on the plugin.

## Scope

- Work only inside this plugin's folder.
- Do not modify the Cheshire Cat AI core or other plugins in the sibling `plugins/` folder unless the user explicitly asks. Read them freely as reference.
- This plugin adds one language-model configuration. Prompts, retrieval, tools and guardrails belong to other plugins and are out of scope.

## Target platform

- **Cheshire Cat AI 1.9.2**, on the 1.x line. Follow the v1 documentation (`https://cheshire-cat-ai.github.io/docs/1/`) and never assume v2 behaviour or APIs.
- Where documentation and the installed core disagree, the installed core wins. The core source is available in the parent folders of this repository: read it before relying on any behaviour.
- The core pieces this plugin depends on, to re-check after any core upgrade:
  - hook `factory_allowed_llms` (`cat/mad_hatter/core_plugin/hooks/factory.py`);
  - `LLMSettings` and `get_llm_from_config` (`cat/factory/llm.py`): the core instantiates the model with `cls._pyclass.default(**saved_settings)`;
  - fallback to the default LLM when instantiation fails (`cat/looking_glass/cheshire_cat.py`, `load_language_model`); the core logs only `Error during LLM instantiation`, without the cause;
  - saving of the model settings without validation (`cat/routes/llm.py`, `upsert_llm_setting`): values may be missing, empty or strings;
  - plugin id derived from the uploaded ZIP file name (`cat/mad_hatter/plugin_extractor.py`, `create_plugin_id`).
- The Cat image runs **Python 3.10** (`core/Dockerfile`): do not use syntax or standard-library features from later versions.
- Library versions in the local image, read with `pip list` in the container because `core/pyproject.toml` is missing: `langchain-openai` 0.1.7, `langchain-core` 0.2.43, `openai` 1.39.0, `pydantic` 2.4.2. Re-read them after an image change instead of assuming.

## Local environment

- The local Cat is the Docker container `cheshire_cat_core`, which mounts `stregattov1/core` on `/app`; admin at `http://localhost:1865/admin`. Starting and stopping it, `docker logs` and read-only `docker exec` checks are allowed locally.
- Read the local admin API key from the container environment (`printenv CCAT_API_KEY`) into a variable; never print it.
- After changing the plugin code, reload it on the local Cat by toggling it off and on (`PUT /plugins/toggle/openai-model-parameters`) **only while the built-in model is selected**; otherwise the Cat falls back to its default model.
- Use `docker logs -t` to get per-line timestamps; the Cat log has none.
- Changing the local model settings or sending messages with the maintainer's OpenAI key costs money: ask first.

## Engineering rules

- **Zero new dependencies.** `langchain_openai` and `pydantic` come with the core. Do not add a `requirements.txt` unless a dependency becomes unavoidable; if it does, no comments, no blank lines, no exact pins (the core parses each line and aborts on the first invalid one).
- **The OpenAI library in the image is old.** It rejects `reasoning_effort` as a direct argument (`Completions.create() got an unexpected keyword argument`). Parameters the library does not know must travel inside `extra_body`, which the library forwards unchecked. This was verified in production on 2026-11-30.
- **Pass `extra_body` to `ChatOpenAI` as a direct argument, never inside `model_kwargs`.** An old `langchain_openai` moves it into `model_kwargs` by itself; a new one has it as a native field and rejects it inside `model_kwargs`.
- **`_pyclass` must be a class**, not a function. Pydantic wraps a class in `ModelPrivateAttr` and the core reads `cls._pyclass.default`; a function is not wrapped and that call fails. `ChatOpenAIWithParameters.__new__` returns a plain `ChatOpenAI`.
- **Do not rename `LLMOpenAIChatWithParametersConfig`** or its fields: the Cat stores the class name as the selected model and the field names as saved settings.
- **Do not rename the ZIP** built by `.tools/package-plugin.py`, and do not put the version in its name: a different name installs a second copy of the plugin.
- **Log why the model failed to load**, naming the field and never the settings, because the core does not log the cause.
- **Panel defaults are the maintainer's recommended values** for the help-desk chatbot (decided 2026-11-30): reasoning effort `low`, verbosity `default`, request timeout 120 s, retries 2. Selecting the plugin's model therefore changes the request compared with the built-in model. Do not change these defaults without the maintainer's agreement.
- **Limits:** request timeout ≥ 30 s, retries 0–10, finite numbers only; enforced in `chat_openai_kwargs.py` and shown in the schema with `ge`/`le`.
- **The timeout is passed as `httpx.Timeout(value, connect=5)`** so the connection timeout stays at the OpenAI library's 5 seconds; a plain number would raise it to the full value. The library defaults (openai 1.39.0) are 600 s and 2 retries; re-check them after an image upgrade.
- **The value "default" means "do not send"** for reasoning effort and verbosity, which some models reject; a cleared timeout or retries field is not sent either. With all four on "default"/empty the request is exactly the built-in model's.
- **Keep the decision logic testable without the Cat.** The function that turns saved settings into `ChatOpenAI` arguments must be pure and import nothing from `cat`.
- **Tests and development scripts live in hidden folders** (`.tests/`, `.tools/`). The Cat imports every `.py` file in a plugin folder except those inside hidden folders.
- Prefer small, explicit code over abstractions. Explain non-obvious choices in comments tied to the core behaviour they depend on.

## Security

- **Never log, print or return the OpenAI API key**, not even partially, and never put it in tests, fixtures or examples.
- Never commit secrets, tokens or production endpoints.
- Flag any security issue or sensitive data found in the repository.

## Production environment

- When the Cat runs on Kubernetes, an AI may use **only read operations**: `kubectl get` and `kubectl logs`, always with an explicit `-n`. Never `exec`, `edit`, `apply`, `delete`, `rollout`, or context or namespace changes. The maintainer provides the namespace and pod names; do not write them into tracked files.
- Every change to production (installing the plugin, switching the model, changing values) is done by the maintainer. The AI prepares instructions and verifies through logs.
- After any change of model settings, verify in the Cat log that there is no `Error during LLM instantiation`: when instantiation fails the core silently falls back to a default model that does not really answer.

## Git

- AIs may propose branch names and commit messages, but never commit, push, or open or merge pull requests on their own.

## Definition of done

- `pytest`, run from the plugin folder, passes. New behaviour comes with new tests.
- If a file is added to the plugin, it is also added to `REQUIRED_FILES` (or `OPTIONAL_FILES`) in `.tools/package-plugin.py` when it must ship, and the ZIP is rebuilt.
- The plugin has been activated on a **local** Cat: the new model appears in *Settings → Language Model*, saves correctly and answers a message, with no instantiation error in the log.
- `README.md` matches the actual parameters and defaults.
- Report what changed, what was verified, and what remains open.
