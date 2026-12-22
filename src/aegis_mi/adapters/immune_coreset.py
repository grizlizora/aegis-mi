"""Adaptive Multi-Prototype C^1 ImmuneRegimeGate coreset & on-device shield cache."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aegis_mi.adapters.outlier_whitening import higham_dtype_floor, probe_and_soft_clamp

__all__ = ["AdaptivePrototypeGate", "compute_self_radius_torch", "ensure_device_cache", "smoothstep_c1"]


def compute_self_radius_torch(self_pts_t: torch.Tensor) -> float:
    """IQR-based nearest-neighbor self-radius on device for V-Detector gating."""
    nn_d = torch.cdist(self_pts_t, self_pts_t).fill_diagonal_(float("inf")).min(dim=-1).values
    q25, q75 = float(torch.quantile(nn_d, 0.25).item()), float(torch.quantile(nn_d, 0.75).item())
    return float(q75 + 1.5 * max(q75 - q25, 1e-6))


def smoothstep_c1(u: torch.Tensor) -> torch.Tensor:
    """Compactly supported C^1 smoothstep: alpha(u) = u^2 (3 - 2u) clamped to [0, 1]."""
    u_c = u.clamp(0.0, 1.0)
    return u_c * u_c * (3.0 - 2.0 * u_c)


@dataclass(frozen=True)
class AdaptivePrototypeGate:
    """Farthest-point novelty-growing multi-prototype coreset with C^1 smooth boundary."""

    protos: torch.Tensor
    r_self: float
    delta_r: float

    @classmethod
    def fit(
        cls, cal_x: torch.Tensor, max_protos: int = 64, novelty_tol: float = 0.15,
        low_precision: bool | None = None,
    ) -> AdaptivePrototypeGate:
        """Fit tight multi-prototype coreset separating BOS attention sinks & benign clusters."""
        x_in = cal_x.detach()
        if x_in.ndim < 2 or x_in.numel() == 0:
            raise ValueError("cal_x must be a non-empty 2D+ tensor")
        is_lp = x_in.dtype in (torch.bfloat16, torch.float16) if low_precision is None else bool(low_precision)
        wd = torch.float64 if x_in.device.type == "cpu" else torch.float32
        w = x_in.reshape(-1, x_in.size(-1)).to(dtype=wd)
        k_lim = max(1, min(int(max_protos), w.size(0)))
        idx0 = int(torch.argmin(torch.linalg.norm(w - w.median(dim=0).values.unsqueeze(0), dim=-1)).item())
        chosen, min_d = [idx0], torch.linalg.norm(w - w[idx0].unsqueeze(0), dim=-1)
        tol = max(float(novelty_tol) * max(float(min_d.median().item()), 1e-3), 1e-6)

        while len(chosen) < k_lim:
            far_idx = int(torch.argmax(min_d).item())
            if float(min_d[far_idx].item()) <= tol:
                break
            chosen.append(far_idx)
            min_d = torch.minimum(min_d, torch.linalg.norm(w - w[far_idx].unsqueeze(0), dim=-1))

        protos = w[chosen].detach()
        w_sm, _, tau_sm, trig_sm = probe_and_soft_clamp(w)
        w_rad = w_sm.to(dtype=wd) if trig_sm else w
        p_rad = protos.clamp(-tau_sm, tau_sm) if (trig_sm and tau_sm > 0.0) else protos
        d_cal, assign = torch.cdist(w_rad, p_rad).min(dim=-1)
        min_cnt = int(torch.bincount(assign, minlength=protos.size(0)).min().item())
        d_loo = (
            torch.cdist(p_rad, p_rad).fill_diagonal_(float("inf")).min(dim=-1).values
            if protos.size(0) >= 2 and min_cnt < 4 else d_cal
        )
        r_base = max(float(torch.quantile(d_cal, 0.99).item()), float(torch.quantile(d_loo, 0.99).item()))
        r_self = max(1e-3, r_base * 1.38 + higham_dtype_floor(w.size(-1), x_in.dtype, is_lp, r_base))
        return cls(protos=protos, r_self=r_self, delta_r=max(0.25 * r_self, 1e-3))

    def nearest(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ([N] min Euclidean distance, [N, D] nearest benign prototype) on flat.device."""
        p = self.protos if (self.protos.device == flat.device and self.protos.dtype == flat.dtype) else (
            self.protos.to(device=flat.device, dtype=flat.dtype)
        )
        min_d, idx = torch.cdist(flat.reshape(-1, p.size(-1)), p).min(dim=-1)
        return min_d, p[idx]

    def min_dist(self, flat: torch.Tensor) -> torch.Tensor:
        return self.nearest(flat)[0]

    def alpha(self, flat: torch.Tensor) -> torch.Tensor:
        return smoothstep_c1((self.min_dist(flat) - self.r_self) / self.delta_r)


_CacheVal = tuple[
    torch.Tensor, torch.Tensor, float, torch.Tensor | None, AdaptivePrototypeGate | None, float, float
]


def ensure_device_cache(
    cache: dict[tuple[torch.device, torch.dtype], _CacheVal], flat: torch.Tensor,
    anchor_state: object | None, norm_bound: float, seed: int, calibration_activations: object | None = None,
) -> _CacheVal:
    """Cache anchor, V-detector self points, task basis, AdaptivePrototypeGate & orth_p95 on device."""
    key = (flat.device, flat.dtype)
    if key in cache:
        return cache[key]
    dev, dt, dim = flat.device, flat.dtype, flat.size(-1)
    c_raw = torch.as_tensor(calibration_activations) if calibration_activations is not None else None
    c0 = c_raw.detach().to(device="cpu", dtype=torch.float32).reshape(-1, dim) if c_raw is not None else None
    if anchor_state is not None:
        anc_t = torch.as_tensor(anchor_state, dtype=dt, device=dev).reshape(-1)
    elif c0 is not None and c0.size(0) >= 1:
        anc_t = c0.median(0).values.to(dev, dt).detach()
    else:
        anc_t = flat.median(0).values.detach()
        if not torch.isfinite(anc_t).all():
            anc_t = torch.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0).median(0).values.detach()
    anc_norm = max(float(torch.linalg.norm(anc_t).item()), 1.0)
    gen = torch.Generator(device="cpu").manual_seed(seed + 109)
    self_pts_t = anc_t.unsqueeze(0) + max(0.15 * norm_bound, 0.25) * torch.randn(
        (12, dim), generator=gen, dtype=torch.float32
    ).to(dev, dt)
    basis_t, proto_gate, orth_p95 = None, None, 0.0
    if c0 is not None and c_raw is not None:
        if c0.size(0) >= 2 and dim >= 2:
            _, _, vh = torch.linalg.svd(c0 - c0.mean(0, keepdim=True), full_matrices=False)
            k = min(max(1, dim // 8), c0.size(0) - 1, 8, vh.size(0))
            basis_t = vh[:k].T.to(dev, dt).detach()
        if c0.size(0) >= 8:
            c_dev, lp = c0.to(dev, dt), c_raw.dtype in (torch.bfloat16, torch.float16)
            proto_gate = AdaptivePrototypeGate.fit(c_dev, low_precision=lp)
            if basis_t is not None:
                cd = c_dev - anc_t.unsqueeze(0)
                c_orth = torch.linalg.norm(cd - (cd @ basis_t) @ basis_t.T, dim=-1)
                orth_p95 = float(torch.quantile(c_orth, 0.95).item())
    rad = compute_self_radius_torch(self_pts_t)
    cache[key] = (anc_t, self_pts_t, rad, basis_t, proto_gate, anc_norm, orth_p95)
    return cache[key]
