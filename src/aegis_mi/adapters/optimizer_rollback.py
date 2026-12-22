"""Zero-dependency safe-basin optimizer rollback for PyTorch & duck-typed GNCO optimizers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

__all__ = ["rollback_optimizer"]

_FUSED_ZERO_BUFS: tuple[str, ...] = (
    "p", "g_prev", "s_prev", "s_prev2", "n_prev", "net_disp",
    "s_buf", "y_buf", "g_ss", "g_sy", "g_yy", "valid_mask",
)
_FUSED_SCALAR_RESETS: dict[str, Any] = {
    "reservoir_b": 0.0,
    "last_energy": 0.0,
    "path_len": 0.0,
    "win_steps": 0,
    "has_n": False,
    "head": 0,
    "count": 0,
    "f_prev": float("inf"),
    "f_ref": 0.0,
    "steps_since_escape": 0,
}


def _zero_if_possible(obj: Any) -> None:
    if obj is None:
        return
    if isinstance(obj, torch.Tensor) or callable(getattr(obj, "zero_", None)):
        obj.zero_()


def rollback_optimizer(
    optimizer: Any, params: Sequence[torch.Tensor], snapshot: Sequence[torch.Tensor],
) -> None:
    """Restore parameter weights from safe-basin snapshot and reset optimizer/GNCO state."""
    with torch.no_grad():
        for p, s in zip(params, snapshot, strict=False):
            p.copy_(s.to(device=p.device, dtype=p.dtype))
        if callable(getattr(optimizer, "reset_state", None)):
            optimizer.reset_state()
            return
        for st in getattr(optimizer, "state", {}).values():
            if not isinstance(st, dict):
                continue
            for buf_name in ("momentum_buffer", "exp_avg"):
                _zero_if_possible(st.get(buf_name))
            ss, fs = st.get("stoch_state"), st.get("fused_state")
            if ss is not None:
                _zero_if_possible(getattr(ss, "m", None))
                _zero_if_possible(getattr(ss, "v", None))
            if fs is not None:
                for attr in _FUSED_ZERO_BUFS:
                    _zero_if_possible(getattr(fs, attr, None))
                for attr, val in _FUSED_SCALAR_RESETS.items():
                    if hasattr(fs, attr):
                        setattr(fs, attr, val)
