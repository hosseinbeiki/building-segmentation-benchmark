"""Configuration loader.

Responsibilities
----------------
1. Load a YAML config file.
2. Expand ``${ENV_VAR}`` references from ``.env`` (gitignored) and the
   process environment.
3. Expand ``${section.key}`` self-references (e.g. ``${model.name}``)
   from the loaded config itself.

All paths in YAML are relative to the repository root unless absolute.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ENV_FILE = _REPO_ROOT / ".env"

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_REF_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_.]*)\}")


def _expand_env(value: Any, env: dict[str, str]) -> Any:
    """Recursively replace ``${VAR}`` with values from ``env``."""
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: env.get(m.group(1), m.group(0)), value)
    if isinstance(value, dict):
        return {k: _expand_env(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v, env) for v in value]
    return value


def _expand_refs(value: Any, root: dict) -> Any:
    """Recursively replace ``${section.key}`` with values from ``root``.

    Unknown references are left as-is (helps debugging).
    """
    if isinstance(value, str):
        def replacer(m: re.Match) -> str:
            parts = m.group(1).split(".")
            node: Any = root
            for p in parts:
                if isinstance(node, dict) and p in node:
                    node = node[p]
                else:
                    return m.group(0)
            return str(node)

        return _REF_PATTERN.sub(replacer, value)
    if isinstance(value, dict):
        return {k: _expand_refs(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_refs(v, root) for v in value]
    return value


def load_config(path: str | Path) -> dict:
    """Load a YAML config with environment and self-reference expansion."""
    if _ENV_FILE.exists():
        load_dotenv(_ENV_FILE, override=False)

    env = dict(os.environ)
    env.setdefault("REPO_ROOT", str(_REPO_ROOT))

    path = Path(path)
    if not path.is_absolute():
        path = _REPO_ROOT / path

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    raw = _expand_env(raw, env)
    raw = _expand_refs(raw, raw)
    return raw


def repo_root() -> Path:
    """Absolute path to the repository root."""
    return _REPO_ROOT
