"""Orthogonal puzzle registry for free cross-domain hybridization (K6)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

PUZZLE_FAMILIES: tuple[str, ...] = (
    "representation_mappers",
    "multivector_dims",
    "feature_extractors",
    "circuit_tracers",
    "causal_interveners",
    "chaos_pruners",
    "safety_probes",
    "safety_shields",
    "alignment_monitors",
)


class PuzzleRegistry:
    """Typed registry mapping orthogonal puzzle families to swappable implementations."""

    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {fam: {} for fam in PUZZLE_FAMILIES}

    def register(self, family: str, name: str) -> Callable[[Any], Any]:
        """Decorator registering a puzzle under a validated family name."""
        if family not in self._store:
            raise KeyError(f"Unknown puzzle family {family!r}; valid: {PUZZLE_FAMILIES}")

        def _wrap(obj: Any) -> Any:
            self._store[family][name] = obj
            return obj

        return _wrap

    def get(self, family: str, name: str) -> Any:
        """Retrieve a registered puzzle implementation."""
        if family not in self._store or name not in self._store[family]:
            raise KeyError(f"Puzzle ({family!r}, {name!r}) is not registered")
        return self._store[family][name]

    def list_family(self, family: str) -> list[str]:
        """List registered puzzle names in deterministic sorted order."""
        if family not in self._store:
            raise KeyError(f"Unknown puzzle family {family!r}")
        return sorted(self._store[family].keys())

    def snapshot(self) -> dict[str, list[str]]:
        """Return full registry inventory across all orthogonal families."""
        return {fam: sorted(items.keys()) for fam, items in self._store.items()}


PUZZLE_REGISTRY = PuzzleRegistry()
