"""Portable filesystem defaults for local experiments.

Every path can be overridden through environment variables. A source checkout
uses ``.spatial-substrate`` inside the repository by default; the consolidated
local suite automatically reuses its sibling ``data`` and ``cache`` folders.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _default_suite_root() -> Path:
    configured = os.environ.get("SPATIAL_SUBSTRATE_SUITE_ROOT")
    if configured:
        return Path(configured).expanduser()
    parent = PROJECT_ROOT.parent
    if PROJECT_ROOT.name == "code" and (parent / "data").exists() and (parent / "cache").exists():
        return parent
    return PROJECT_ROOT / ".spatial-substrate"


SUITE_ROOT = _default_suite_root()
DATA_HOME = Path(os.environ.get("SPATIAL_LAB_HOME", SUITE_ROOT / "data")).expanduser()
HF_CACHE = Path(os.environ.get("HF_HOME", SUITE_ROOT / "cache" / "huggingface")).expanduser()
PIP_CACHE = Path(os.environ.get("PIP_CACHE_DIR", SUITE_ROOT / "cache" / "pip")).expanduser()


def runtime_python() -> Path:
    configured = os.environ.get("SPATIAL_LAB_PYTHON")
    if configured:
        return Path(configured).expanduser()
    bundled = SUITE_ROOT / "runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return bundled if bundled.exists() else Path(sys.executable)
