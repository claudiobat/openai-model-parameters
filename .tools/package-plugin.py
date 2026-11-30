"""Build the zip to install from the Cheshire Cat admin panel (Plugins -> Upload).

Run it as `python .tools/package-plugin.py`; it works from any directory and
uses only the standard library. The zip is written to `dist/` (git-ignored).

It lives in `.tools/`, not in the plugin root, because Cheshire Cat imports
every `.py` it finds in a plugin folder except those in hidden folders.

The zip file name is fixed on purpose and carries no version. Cheshire Cat 1.9.2
derives the plugin id, and so the install folder, from the uploaded file name
(`cat/mad_hatter/plugin_extractor.py`, `create_plugin_id`: slugify of the name
without extension, `_` as separator), ignoring the folder inside the zip.
A versioned name such as `openai-model-parameters-0.2.0.zip` would become a new
plugin `openai_model_parameters_0_2_0` next to the old one instead of replacing
it. With a fixed name every upload replaces the same plugin. The version is
printed and lives in `plugin.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


REPO_ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = REPO_ROOT / "dist"

# Plugin id as the Cat will compute it from the zip name. Also used as the
# single top-level folder inside the zip.
PLUGIN_ID = "openai_model_parameters"
ZIP_NAME = f"{PLUGIN_ID}.zip"

# Nothing ships unless it is listed here. Development material (AI_BEHAVIOUR.md,
# AGENTS.md, CLAUDE.md, PIANO_SVILUPPO.md, .tests/, .tools/, .git/) stays out.
# `settings.json` must never be listed: it is local state, not source.
REQUIRED_FILES = (
    "plugin.json",
    "openai_model_parameters.py",
    "chat_openai_kwargs.py",
    "README.md",
    "LICENSE",
)
# Shipped only if present. See AI_BEHAVIOUR.md before adding requirements.txt.
OPTIONAL_FILES = (
    "requirements.txt",
    "logo.png",
)


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    sys.exit(1)


def load_metadata() -> dict:
    path = REPO_ROOT / "plugin.json"
    if not path.is_file():
        fail("plugin.json not found")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        fail(f"plugin.json is not valid JSON: {error}")
    for key in ("name", "version"):
        if not metadata.get(key):
            fail(f"plugin.json has no '{key}'")
    return metadata


def collect_files() -> list[str]:
    missing = [name for name in REQUIRED_FILES if not (REPO_ROOT / name).is_file()]
    if missing:
        fail(f"missing required files: {', '.join(missing)}")
    optional = [name for name in OPTIONAL_FILES if (REPO_ROOT / name).is_file()]
    return list(REQUIRED_FILES) + optional


def check_requirements() -> None:
    # The core parses requirements.txt line by line and aborts on the first
    # invalid one: no comments, no blank lines.
    path = REPO_ROOT / "requirements.txt"
    if not path.is_file():
        return
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            fail(f"requirements.txt line {number} is blank or a comment")


def build() -> Path:
    metadata = load_metadata()
    files = collect_files()
    check_requirements()

    DIST_DIR.mkdir(exist_ok=True)
    target = DIST_DIR / ZIP_NAME
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(REPO_ROOT / name, f"{PLUGIN_ID}/{name}")

    print(f"{metadata['name']} {metadata['version']} -> {target}")
    for name in files:
        print(f"  {PLUGIN_ID}/{name}")
    return target


if __name__ == "__main__":
    build()
