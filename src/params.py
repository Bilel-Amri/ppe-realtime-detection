"""Load and fingerprint ``params.yaml``.

The file is the single source of truth for the knobs that DVC tracks.  A
missing file is tolerated so that the historical code paths (``CFG`` in
:mod:`src.config`) keep working unchanged; callers fall back to their own
defaults in that case.

This module deliberately has no side effects and does not import Ultralytics,
torch or the API layer.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from src.config import PROJECT_ROOT

DEFAULT_PARAMS_PATH: Path = PROJECT_ROOT / "params.yaml"


def resolve_params_path(path: Optional[str | Path] = None) -> Path:
    """Return the params file to use (CLI > ``PPE_PARAMS`` > repo default)."""
    if path:
        return Path(path).expanduser()
    env_path = os.environ.get("PPE_PARAMS")
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_PARAMS_PATH


def load_params(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Parse ``params.yaml`` into a plain dictionary.

    Returns an empty dict when the file does not exist (backward compatible).
    Raises when the file exists but is not a YAML mapping.
    """
    resolved = resolve_params_path(path)
    if not resolved.exists():
        return {}
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - dependency is in requirements-dev
        raise RuntimeError(
            "PyYAML is required to read params.yaml (pip install PyYAML)."
        ) from exc

    payload = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"params file '{resolved}' must contain a YAML mapping")
    return payload


def get_param(params: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    """Read a nested value such as ``data.augmentation.enabled``."""
    current: Any = params
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def canonical_json(value: Any) -> str:
    """Stable JSON encoding used for hashing (sorted keys, no whitespace)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def params_fingerprint(params: Dict[str, Any]) -> str:
    """SHA-256 of the canonical params document (dataset/run identity)."""
    return hashlib.sha256(canonical_json(params).encode("utf-8")).hexdigest()


__all__ = [
    "DEFAULT_PARAMS_PATH",
    "resolve_params_path",
    "load_params",
    "get_param",
    "canonical_json",
    "params_fingerprint",
]
