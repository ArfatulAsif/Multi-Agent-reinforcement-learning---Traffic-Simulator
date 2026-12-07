"""Loading and merging of config.yaml."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    """Read the YAML config. Relative paths are resolved from the project root."""
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = ROOT / path
    with open(path) as f:
        return yaml.safe_load(f)


def deep_update(base: dict, override: dict) -> dict:
    """Return a copy of `base` with `override` merged in recursively."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
