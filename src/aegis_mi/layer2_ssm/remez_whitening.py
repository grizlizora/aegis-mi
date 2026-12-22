"""Zero-sync batched Remez-3 Polar-Express whitening and parameter-free spectral knee selector."""

from __future__ import annotations

import math

import numpy as np
import torch

__all__ = ["adaptive_knee_horizon", "polar_express_remez3_batch"]

_C_REM = 2.0 / (3.0 * math.sqrt(3.0))


def polar_express_remez3_batch(
    cov_batch: torch.Tensor,
    shrink: float = 0.05,
    iters: int = 5,
) -> torch.Tensor:
    """Compute (C_s)^{-1/2} for [B, r, r] or [r, r] SPD covariances with zero eigh/item/CPU sync."""
    squeezed = cov_batch.ndim == 2
    cov = cov_batch.unsqueeze(0) if squeezed else cov_batch
    if cov.ndim != 3 or cov.size(-1) != cov.size(-2) or cov.size(-1) == 0:
        raise ValueError("cov_batch must have shape [B, r, r] or [r, r] with r >= 1")
    r = cov.size(-1)
    eye = torch.eye(r, device=cov.device, dtype=cov.dtype).unsqueeze(0)
    tr_mean = cov.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-24)
    sh = float(min(max(shrink, 1e-4), 0.99))
    a_mat = (1.0 - sh) * cov + (sh * tr_mean) * eye
    s0 = a_mat.square().sum(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-12)
    y = a_mat / s0
    z = eye.expand_as(y).clone()
    l_val = ((sh * tr_mean) / s0).clamp(1e-4, 0.99).sqrt()
    u_val = torch.ones_like(l_val)
    for _ in range(max(1, int(iters))):
        s2 = l_val * l_val + l_val * u_val + u_val * u_val
        num_lu = l_val * u_val * (l_val + u_val)
        d_k = (num_lu / s2) + _C_REM * s2.sqrt()
        a_c = 2.0 / d_k
        b_c = -2.0 / (d_k * s2)
        q = a_c * eye + b_c * y
        z = z @ q
        y = q @ y @ q
        l_n = (2.0 * num_lu) / (d_k * s2)
        u_n = (2.0 * _C_REM * s2.sqrt()) / d_k
        l_val = torch.minimum(l_n, u_n).clamp(1e-4, 1.0)
        u_val = torch.maximum(l_n, u_n).clamp_min(1.0)
    out = z * s0.rsqrt()
    return out.squeeze(0) if squeezed else out


def adaptive_knee_horizon(
    values: torch.Tensor | np.ndarray,
    k_min: int = 4,
    k_max: int = 32,
) -> int:
    """Parameter-free perpendicular-chord spectral knee selector with flatness guards."""
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
    else:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    m = int(arr.size)
    if m == 0:
        return max(1, int(k_min))
    v = np.sort(arr)[::-1]
    lo = max(1, min(int(k_min), m))
    hi = max(lo, min(int(k_max), m))
    if hi <= lo or m < 3:
        return hi
    s = v[:hi]
    span = float(s[0] - s[-1])
    if not math.isfinite(span) or span < 1e-6:
        return hi
    t = np.linspace(0.0, 1.0, hi, dtype=np.float64)
    yn = (s - s[-1]) / span
    dev = np.abs(t + yn - 1.0) / math.sqrt(2.0)
    best_rel = int(np.argmax(dev[lo - 1 :]))
    best_idx = (lo - 1) + best_rel
    if float(dev[best_idx]) < 1e-4:
        return hi
    return int(max(lo, min(hi, best_idx + 1)))
