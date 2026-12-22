"""O(k^2 D) Woodbury-dualized scale-normalized Tikhonov nullspace projections (NumPy & PyTorch)."""

from __future__ import annotations

import numpy as np
import torch

__all__ = ["woodbury_tikhonov_np", "woodbury_tikhonov_torch"]


def woodbury_tikhonov_np(v: np.ndarray, basis: np.ndarray, mu: float = 1e6) -> np.ndarray:
    """Apply P_tikh v = v - B ((scale/mu) I_k + B^T B)^{-1} (B^T v) in FP64."""
    vf = np.asarray(v, dtype=np.float64)
    b_mat = np.asarray(basis, dtype=np.float64)
    if b_mat.ndim == 1:
        b_mat = b_mat.reshape(-1, 1)
    d, k = b_mat.shape
    if d == 0 or k == 0 or not np.all(np.isfinite(b_mat)):
        return vf.copy()
    scale = max(float(np.sum(b_mat * b_mat)) / float(d), 1e-12)
    reg = scale / max(float(mu), 1e-12)
    gram = b_mat.T @ b_mat + reg * np.eye(k, dtype=np.float64)
    if vf.ndim == 1:
        if vf.size != d:
            return vf.copy()
        coef = np.linalg.solve(gram, b_mat.T @ vf)
        return np.asarray(vf - b_mat @ coef, dtype=np.float64)
    if vf.shape[-1] != d:
        return vf.copy()
    flat = vf.reshape(-1, d)
    coef = np.linalg.solve(gram, b_mat.T @ flat.T)
    return np.asarray((flat - (b_mat @ coef).T).reshape(vf.shape), dtype=np.float64)


def woodbury_tikhonov_torch(v: torch.Tensor, basis: torch.Tensor, mu: float = 1e6) -> torch.Tensor:
    """Apply O(k^2 D) Woodbury-dualized scale-normalized Tikhonov projection on device (0 syncs)."""
    b_mat = basis.unsqueeze(-1) if basis.ndim == 1 else basis
    d, k = b_mat.size(0), b_mat.size(1)
    if d == 0 or k == 0 or v.size(-1) != d:
        return v
    orig_dt = v.dtype
    work_dt = torch.float64 if v.dtype == torch.float64 else torch.float32
    bf = b_mat.to(device=v.device, dtype=work_dt)
    vf = v.to(dtype=work_dt)
    scale = (bf.square().sum() / float(d)).clamp_min(1e-12)
    reg = scale / max(float(mu), 1e-12)
    eye = torch.eye(k, device=v.device, dtype=work_dt)
    gram = bf.transpose(0, 1) @ bf + reg * eye
    if vf.ndim == 1:
        rhs = (bf.transpose(0, 1) @ vf).unsqueeze(-1)
        coef = torch.linalg.solve(gram, rhs).squeeze(-1)
        return (vf - bf @ coef).to(dtype=orig_dt)
    flat = vf.reshape(-1, d)
    rhs = bf.transpose(0, 1) @ flat.transpose(0, 1)
    coef = torch.linalg.solve(gram, rhs)
    return (flat - (bf @ coef).transpose(0, 1)).reshape(vf.shape).to(dtype=orig_dt)
