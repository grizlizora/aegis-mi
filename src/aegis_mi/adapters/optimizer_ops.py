"""Zero-dependency single-sync probe extraction, LR scaling, rollback & GNCO telemetry helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from aegis_mi.adapters.optimizer_rollback import rollback_optimizer

__all__ = [
    "apply_lr_scale", "build_probe_slices", "collect_unique_params",
    "extract_single_sync", "read_gnco_telemetry", "rollback_optimizer",
]


def collect_unique_params(optimizer: Any) -> list[torch.Tensor]:
    """Collect unique parameter tensors across optimizer.param_groups in stable order."""
    seen, params = set[int](), list[torch.Tensor]()
    for grp in getattr(optimizer, "param_groups", ()):
        for p in grp.get("params", ()):
            if isinstance(p, torch.Tensor) and id(p) not in seen:
                seen.add(id(p))
                params.append(p)
    return params


def build_probe_slices(params: Sequence[torch.Tensor], probe_numel: int) -> list[tuple[torch.Tensor, int]]:
    """Pre-index parameter slices summing to <= probe_numel for single-sync gradient probing."""
    rem, slices = max(0, int(probe_numel)), list[tuple[torch.Tensor, int]]()
    for p in params:
        if (n := min(int(p.numel()), rem)) > 0:
            slices.append((p, n))
            rem -= n
        if rem <= 0:
            break
    return slices


def _as_1d(val: torch.Tensor | float | None, default: float, dev: torch.device) -> torch.Tensor:
    return val.detach().float().reshape(1).to(dev) if isinstance(val, torch.Tensor) else torch.tensor(
        [default if val is None else float(val)], dtype=torch.float32, device=dev,
    )


def extract_single_sync(
    loss: torch.Tensor | float, kl_loss: torch.Tensor | float | None,
    probe_slices: Sequence[tuple[torch.Tensor, int]],
) -> tuple[float, float, bool, np.ndarray]:
    """Pack loss, kl, finiteness, and probe vector into a SINGLE Tensor.tolist() host sync."""
    dev = loss.device if isinstance(loss, torch.Tensor) else (
        probe_slices[0][0].device if probe_slices else torch.device("cpu")
    )
    l_t, k_t = _as_1d(loss, 0.0, dev), _as_1d(kl_loss, 1.0, dev)
    chunks = [(p.grad if p.grad is not None else p).detach().float().reshape(-1)[:n] for p, n in probe_slices]
    if chunks:
        p_vec = torch.cat([c.to(dev) for c in chunks], dim=0)
        tail = [torch.isfinite(p_vec).all().float().reshape(1), p_vec]
    else:
        tail = [torch.ones(1, dtype=torch.float32, device=dev)]
    packed = torch.cat([l_t, k_t, *tail], dim=0).tolist()
    return float(packed[0]), float(packed[1]), bool(packed[2] > 0.5), np.asarray(packed[3:], dtype=np.float64)


def apply_lr_scale(
    optimizer: Any, base_lrs: Sequence[float], fused_bases: dict[int, tuple[float, float]],
    scale: float, min_lr: float, damp_reservoir: bool,
) -> float:
    """Scale param_groups LR, sync duck-typed optimizer.lr, and scale GNCO fused_state."""
    groups = getattr(optimizer, "param_groups", ())
    for grp, base_lr in zip(groups, base_lrs, strict=False):
        grp["lr"] = max(float(min_lr), float(base_lr) * float(scale))
    eff_lr = float(groups[0]["lr"]) if groups else max(float(min_lr), 0.0)
    if hasattr(optimizer, "lr"):
        optimizer.lr = eff_lr
    for st in getattr(optimizer, "state", {}).values():
        fs = st.get("fused_state") if isinstance(st, dict) else None
        if fs is None:
            continue
        key = id(fs)
        cur_eta = _as_host_float(getattr(fs, "eta", None))
        if key not in fused_bases and cur_eta is not None and cur_eta > 0.0:
            cur_alp = _as_host_float(getattr(fs, "alpha_pre", None))
            fused_bases[key] = (cur_eta, cur_alp if cur_alp is not None else eff_lr)
        if key in fused_bases:
            b_eta, b_alp = fused_bases[key]
            if hasattr(fs, "eta"):
                fs.eta = max(float(min_lr), b_eta * float(scale))
            if hasattr(fs, "alpha_pre"):
                fs.alpha_pre = max(float(min_lr), b_alp * float(scale))
        if damp_reservoir and hasattr(fs, "reservoir_b"):
            fs.reservoir_b = 0.0
    return eff_lr


def _as_host_float(val: Any) -> float | None:
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None


def read_gnco_telemetry(optimizer: Any) -> dict[str, float]:
    """Read host-float GNCO telemetry fields with strictly ZERO GPU-CPU synchronizations."""
    tele: dict[str, float] = {}
    tau_mats: list[float] = []
    epd_vals: list[float] = []
    for st in (s for s in getattr(optimizer, "state", {}).values() if isinstance(s, dict)):
        if (ltm := _as_host_float(st.get("last_tau_mat"))) is not None:
            tau_mats.append(ltm)
        epd = st.get("escape_poll_due")
        if isinstance(epd, bool):
            epd_vals.append(1.0 if epd else 0.0)
        elif (ef := _as_host_float(epd)) is not None:
            epd_vals.append(ef)
        ss, fs = st.get("stoch_state"), st.get("fused_state")
        if ss is not None and (tm := _as_host_float(getattr(ss, "tau_m", None))) is not None:
            tele["stoch_tau_m"] = tm
        if fs is not None:
            for attr, key in (("eta", "fused_eta"), ("reservoir_b", "fused_reservoir_b")):
                if (fv := _as_host_float(getattr(fs, attr, None))) is not None:
                    tele[key] = fv
            if (p4q := _as_host_float(getattr(fs, "p4_q", None))) is not None and p4q != -1.0:
                tele["fused_p4_q"] = p4q
    if not tau_mats and (top_ltm := _as_host_float(getattr(optimizer, "last_tau_mat", None))) is not None:
        tau_mats.append(top_ltm)
    if tau_mats:
        t_max = max(tau_mats)
        tele["last_tau_mat"] = t_max
        tele["tau_mat_max"] = t_max
        tele["tau_mat_mean"] = sum(tau_mats) / len(tau_mats)
    if epd_vals:
        tele["escape_poll_due"] = max(epd_vals)
    return tele
