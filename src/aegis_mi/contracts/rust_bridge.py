"""Bridge to compiled Rust PyO3 hot kernel with transparent pure-Python parity fallback."""

from __future__ import annotations

import importlib
from types import ModuleType

_RUST_CORE: ModuleType | None = None
_TRIED_LOAD = False


def get_rust_core() -> ModuleType | None:
    """Return compiled aegis_mi._rust_core extension if installed, else None."""
    global _RUST_CORE, _TRIED_LOAD
    if not _TRIED_LOAD:
        _TRIED_LOAD = True
        try:
            _RUST_CORE = importlib.import_module("aegis_mi._rust_core")
        except ImportError:
            _RUST_CORE = None
    return _RUST_CORE


def rust_available() -> bool:
    """Return True when the native PyO3 Rust kernel is loaded."""
    return get_rust_core() is not None
