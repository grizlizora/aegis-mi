"""Zero-dependency duck-typed protocols, output extractors & state snapshots for CausalSheafLayer."""

from __future__ import annotations

import copy
import dataclasses
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn as nn

from aegis_mi.adapters.sheaf_state import restore_sheaf_state, snapshot_sheaf_state

__all__ = [
    "CausalSheafProtocol",
    "CoWTransitionProtocol",
    "SheafOutputProtocol",
    "extract_sheaf_hidden",
    "is_causal_sheaf_layer",
    "replace_sheaf_hidden",
    "restore_sheaf_state",
    "snapshot_sheaf_state",
]


@runtime_checkable
class SheafOutputProtocol(Protocol):
    hidden_states: torch.Tensor


@runtime_checkable
class CoWTransitionProtocol(Protocol):
    fast_a: Any
    fast_b: Any
    fast_bias: Any

    def verify_base_integrity(self) -> bool: ...


@runtime_checkable
class CausalSheafProtocol(Protocol):
    transition: CoWTransitionProtocol

    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...
    def adapt_few_shot(self, *args: Any, **kwargs: Any) -> dict[str, Any]: ...


def is_causal_sheaf_layer(obj: object) -> bool:
    """Detect duck-typed CausalSheafLayer without importing external packages."""
    return (
        isinstance(obj, nn.Module)
        and hasattr(obj, "adapt_few_shot")
        and hasattr(getattr(obj, "transition", None), "verify_base_integrity")
    )


def extract_sheaf_hidden(output: Any) -> tuple[torch.Tensor | None, str]:
    """Extract hidden tensor and container kind from Tensor, tuple, SheafOutput, or ModelOutput."""
    if isinstance(output, torch.Tensor):
        return output, "tensor"
    if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0], "tuple"
    hs = getattr(output, "hidden_states", None)
    if isinstance(hs, torch.Tensor):
        return hs, "sheaf_output"
    lhs = getattr(output, "last_hidden_state", None)
    if isinstance(lhs, torch.Tensor):
        return lhs, "model_output"
    return None, "unknown"


def replace_sheaf_hidden(output: Any, kind: str, tensor: torch.Tensor) -> Any:
    """Re-wrap modified hidden tensor preserving metadata fields on structured outputs."""
    if kind == "tensor":
        return tensor
    if kind == "tuple":
        return (tensor, *output[1:])
    if kind in {"sheaf_output", "model_output"}:
        field_name = "hidden_states" if kind == "sheaf_output" else "last_hidden_state"
        if dataclasses.is_dataclass(output) and not isinstance(output, type):
            return dataclasses.replace(output, **{field_name: tensor})
        dup = copy.copy(output)
        object.__setattr__(dup, field_name, tensor)
        return dup
    return output
