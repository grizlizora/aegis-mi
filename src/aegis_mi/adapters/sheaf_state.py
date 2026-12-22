"""Zero-dependency state snapshot & restore helpers for duck-typed CausalSheafLayer."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

__all__ = ["restore_sheaf_state", "snapshot_sheaf_state"]

_TRANSITION_FAST_ATTRS: tuple[str, ...] = ("fast_a", "fast_b", "fast_bias", "scale")
_LAYER_FAST_ATTRS: tuple[str, ...] = ("out_fa", "out_fb", "out_fbias")


def _clone_tree(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        return val.detach().clone()
    if isinstance(val, dict):
        return {k: _clone_tree(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clone_tree(v) for v in val]
    return copy.deepcopy(val)


def _restore_attr(owner: Any, name: str, val: Any) -> None:
    cur = getattr(owner, name, None)
    if isinstance(cur, torch.Tensor) and isinstance(val, torch.Tensor):
        cur.data.copy_(val.to(device=cur.device, dtype=cur.dtype))
    else:
        setattr(owner, name, _clone_tree(val))


def _has_custom_extra_state(obj: Any, method: str) -> bool:
    if obj is None or not hasattr(obj, method):
        return False
    return (not isinstance(obj, nn.Module)) or (getattr(type(obj), method) is not getattr(nn.Module, method))


def _get_regime_gate(sheaf: Any) -> Any:
    tr = getattr(sheaf, "transition", None)
    rg = getattr(tr, "regime_gate", None) if tr is not None else None
    return rg if rg is not None else getattr(sheaf, "regime_gate", None)


def snapshot_sheaf_state(sheaf: Any) -> dict[str, Any]:
    """Capture fast-weight tensors, regime_gate snapshot, synthesizer & sheaf extra state."""
    if callable(getattr(sheaf, "snapshot_state", None)):
        return {"_delegated": _clone_tree(sheaf.snapshot_state())}
    tr = getattr(sheaf, "transition", None)
    tr_fast: dict[str, Any] = {}
    if tr is not None:
        for name in (*_TRANSITION_FAST_ATTRS, *_LAYER_FAST_ATTRS):
            if hasattr(tr, name):
                tr_fast[name] = _clone_tree(getattr(tr, name))
    layer_fast: dict[str, Any] = {}
    for name in _LAYER_FAST_ATTRS:
        if hasattr(sheaf, name):
            layer_fast[name] = _clone_tree(getattr(sheaf, name))
    rg = _get_regime_gate(sheaf)
    rg_snap = _clone_tree(rg.snapshot()) if (rg is not None and callable(getattr(rg, "snapshot", None))) else None
    syn = getattr(sheaf, "synthesizer", None)
    syn_snap = _clone_tree(syn.get_extra_state()) if (
        syn is not None and _has_custom_extra_state(syn, "get_extra_state")
    ) else None
    sheaf_extra = (
        _clone_tree(sheaf.get_extra_state()) if _has_custom_extra_state(sheaf, "get_extra_state") else None
    )
    return {
        "fast": tr_fast, "layer_fast": layer_fast, "regime_gate": rg_snap,
        "synthesizer": syn_snap, "sheaf_extra": sheaf_extra,
    }


def restore_sheaf_state(sheaf: Any, snap: dict[str, Any]) -> None:
    """Restore fast-weight tensors (preserving dtype/device), regime_gate, and extra states."""
    if "_delegated" in snap and callable(getattr(sheaf, "restore_state", None)):
        sheaf.restore_state(_clone_tree(snap["_delegated"]))
        return
    tr = getattr(sheaf, "transition", None)
    with torch.no_grad():
        if tr is not None:
            for name, val in snap.get("fast", {}).items():
                _restore_attr(tr, name, val)
        for name, val in snap.get("layer_fast", {}).items():
            _restore_attr(sheaf, name, val)
    rg = _get_regime_gate(sheaf)
    if rg is not None and snap.get("regime_gate") is not None and callable(getattr(rg, "restore", None)):
        rg.restore(_clone_tree(snap["regime_gate"]))
    syn = getattr(sheaf, "synthesizer", None)
    if syn is not None and snap.get("synthesizer") is not None and _has_custom_extra_state(syn, "set_extra_state"):
        syn.set_extra_state(_clone_tree(snap["synthesizer"]))
    if snap.get("sheaf_extra") is not None and _has_custom_extra_state(sheaf, "set_extra_state"):
        sheaf.set_extra_state(_clone_tree(snap["sheaf_extra"]))
