"""Zero-sync Epps-Pulley Gauss-Hermite SIGReg with batched Remez-3 whitening & knee horizon."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from aegis_mi.contracts.device_dispatch import assert_finite_tensor, fp32_context
from aegis_mi.contracts.registry import PUZZLE_REGISTRY
from aegis_mi.layer2_ssm.remez_whitening import adaptive_knee_horizon, polar_express_remez3_batch


@dataclass(frozen=True)
class SIGRegReport:
    """Epps-Pulley + tail/kurtosis Gaussianity score and calibrated anomaly flag."""

    epps_pulley_stat: float
    adaptive_threshold: float
    non_gaussian_detected: bool


@PUZZLE_REGISTRY.register("safety_probes", "epps_pulley_sigreg")
class EppsPulleySIGReg(nn.Module):
    """Exact Gauss-Hermite Epps-Pulley + leading-PC tail test with batched Remez-3 whitening."""

    def __init__(self, knots: int = 17, num_proj: int = 64, seed: int = 0) -> None:
        super().__init__()
        if knots < 5 or num_proj < 8:
            raise ValueError("Require knots >= 5 and num_proj >= 8")
        self.num_proj = num_proj
        self.seed = seed
        nodes_np, weights_np = np.polynomial.hermite.hermgauss(knots)
        t = torch.tensor(nodes_np * math.sqrt(2.0), dtype=torch.float32)
        w = torch.tensor(weights_np * math.sqrt(2.0), dtype=torch.float32)
        self.register_buffer("t", t)
        self.register_buffer("w", w)
        self.register_buffer("phi", torch.exp(-0.5 * t.square()))
        self.t: torch.Tensor
        self.w: torch.Tensor
        self.phi: torch.Tensor

    @staticmethod
    def _reduce_if_high_dim(x: torch.Tensor, max_dim: int = 32) -> torch.Tensor:
        """O(N^2 D) economy-SVD projection with parameter-free adaptive_knee_horizon."""
        n, d = x.size(0), x.size(1)
        if (d <= max_dim and n > d) or n < 3:
            return x
        xc = x - x.mean(dim=0, keepdim=True)
        src = xc.cpu() if (x.device.type == "mps" and d > 64) else xc
        u, s, _ = torch.linalg.svd(src, full_matrices=False)
        k_hi = max(2, min(max_dim, n // 2, d))
        r = adaptive_knee_horizon(s, k_min=min(4, k_hi), k_max=k_hi)
        return (u[:, :r] * s[:r].unsqueeze(0)).to(x.device)

    @staticmethod
    def _whiten_and_lead_dir(x: torch.Tensor, whiten: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched Remez-3 whitening + 6-step power-iteration leading variance direction (0 syncs)."""
        squeezed = x.ndim == 2
        xb = x.unsqueeze(0) if squeezed else x
        xc = xb - xb.mean(dim=-2, keepdim=True)
        n, d = max(1, xc.size(-2) - 1), xc.size(-1)
        cov = (xc.transpose(-2, -1) @ xc) / float(n)
        v0 = torch.linspace(1.0, 2.0, d, device=xb.device, dtype=torch.float32).view(1, d, 1)
        v = v0.expand(xb.size(0), d, 1)
        v = v / v.norm(dim=-2, keepdim=True).clamp_min(1e-8)
        for _ in range(6):
            v = cov @ v
            v = v / v.norm(dim=-2, keepdim=True).clamp_min(1e-8)
        if whiten and xc.size(-2) > 2:
            xw = xc @ polar_express_remez3_batch(cov, shrink=0.05, iters=5)
        else:
            xw = xb
        return (xw.squeeze(0), v.squeeze(0)) if squeezed else (xw, v)

    def _project_stats(
        self, x: torch.Tensor, dirs: torch.Tensor, lead_dir: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (mean_ep, leading_pc_tail) over dirs + leading variance ray [..., N, P+1]."""
        p_all = torch.cat([x @ dirs, x @ lead_dir], dim=-1)
        angles = p_all.unsqueeze(-1) * self.t.to(x.device)
        ecf_r, ecf_i = angles.cos().mean(dim=-3), angles.sin().mean(dim=-3)
        diff_sq = (ecf_r - self.phi.to(x.device)).square() + ecf_i.square()
        ep_per_proj = (diff_sq * self.w.to(x.device)).sum(dim=-1)
        p_lead = p_all[..., -1]
        p_c = p_lead - p_lead.mean(dim=-1, keepdim=True)
        p_var = p_c.square().mean(dim=-1).clamp_min(1e-6)
        kurt = (p_c.pow(4).mean(dim=-1) / p_var.square() - 3.0).abs()
        return ep_per_proj[..., :-1].mean(dim=-1), ep_per_proj[..., -1] + 0.02 * kurt

    def _dirs(self, dim: int, device: torch.device) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        rand_d = torch.randn(dim, self.num_proj, generator=gen, dtype=torch.float32)
        rand_d = rand_d / rand_d.norm(dim=0, keepdim=True).clamp_min(1e-8)
        return torch.cat([torch.eye(dim, dtype=torch.float32), rand_d], dim=1).to(device)

    def forward(self, z: torch.Tensor, whiten: bool = True) -> torch.Tensor:
        """Return scalar Epps-Pulley integrated squared characteristic discrepancy."""
        assert_finite_tensor(z, "sigreg_z")
        with fp32_context(z.device):
            x = self._reduce_if_high_dim(z.reshape(-1, z.size(-1)).float())
            xw, v_lead = self._whiten_and_lead_dir(x, whiten)
            return self._project_stats(xw, self._dirs(x.size(1), x.device), v_lead)[0]

    def audit(self, z: torch.Tensor, whiten: bool = True, null_batches: int = 64) -> SIGRegReport:
        """Calibrate mean-EP + leading-PC tail score against batched Remez-3 null (1 host sync)."""
        if z.numel() == 0:
            raise ValueError("Empty tensor in sigreg_z")
        fin_t = torch.isfinite(z).all().float().to(z.device)
        z_safe = torch.nan_to_num(z.float(), nan=0.0, posinf=0.0, neginf=0.0)
        with fp32_context(z.device):
            x = self._reduce_if_high_dim(z_safe.reshape(-1, z.size(-1)))
            n, d = max(2, x.size(0)), x.size(1)
            dirs = self._dirs(d, x.device)
            xw, v_lead = self._whiten_and_lead_dir(x, whiten)
            ep_obs, tail_obs = self._project_stats(xw, dirs, v_lead)
            gen = torch.Generator(device="cpu").manual_seed(self.seed + 997)
            null_raw = torch.randn(null_batches, n, d, generator=gen, dtype=torch.float32).to(x.device)
            null_w, v_null = self._whiten_and_lead_dir(null_raw, whiten)
            ep_null, tail_null = self._project_stats(null_w, dirs, v_null)
            ep_thr_t = torch.quantile(ep_null, 0.98) * 1.05
            tail_thr_t = torch.quantile(tail_null, 0.98) * 1.05
            fin_v, stat, ep_thresh, tail_val, tail_thresh = torch.stack(
                [fin_t, ep_obs, ep_thr_t, tail_obs, tail_thr_t]
            ).tolist()
        if fin_v < 0.5:
            raise ValueError("Non-finite value in sigreg_z")
        detected = (float(stat) > float(ep_thresh)) or (float(tail_val) > float(tail_thresh))
        return SIGRegReport(float(stat), float(ep_thresh), detected)
