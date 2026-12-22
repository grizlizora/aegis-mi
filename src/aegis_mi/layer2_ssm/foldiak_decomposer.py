"""Scale-invariant Földiák anti-Hebbian lateral inhibition with homeostatic thresholds."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from aegis_mi.contracts.device_dispatch import assert_finite_tensor, fp32_context
from aegis_mi.contracts.registry import PUZZLE_REGISTRY


@dataclass(frozen=True)
class FoldiakStepMetrics:
    """Telemetry from one deterministic scale-invariant Földiák anti-Hebbian update step."""

    mean_active_rate: float
    lateral_spectral_norm: float
    reconstruction_r2: float
    dead_feature_fraction: float


@PUZZLE_REGISTRY.register("feature_extractors", "foldiak_lateral_inhibition")
class FoldiakDecomposer(nn.Module):
    """Sparse feature decomposer with scale-normalized thresholds & ||W||_2 < 0.95 contraction."""

    def __init__(
        self,
        d_in: int,
        n_features: int,
        target_rate: float = 0.15,
        settle_steps: int = 8,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if d_in <= 0 or n_features <= 0 or not (0.01 <= target_rate <= 0.5):
            raise ValueError("Invalid dimensions or target_rate for FoldiakDecomposer")
        self.d_in, self.n_features = d_in, n_features
        self.target_rate, self.settle_steps = target_rate, settle_steps

        gen = torch.Generator(device="cpu").manual_seed(seed)
        q_init = torch.randn(n_features, d_in, generator=gen, dtype=torch.float32)
        q_init = q_init / q_init.norm(dim=1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("feedforward_q", q_init)
        self.register_buffer("lateral_w", torch.zeros(n_features, n_features, dtype=torch.float32))
        self.register_buffer("thresholds", torch.full((n_features,), 0.1, dtype=torch.float32))
        self.feedforward_q: torch.Tensor
        self.lateral_w: torch.Tensor
        self.thresholds: torch.Tensor

    @staticmethod
    def _rms_scale(xf: torch.Tensor) -> torch.Tensor:
        return xf.square().mean().sqrt().clamp_min(1e-6)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Settle recurrent lateral inhibition with scale-normalized thresholds & relative stop."""
        assert_finite_tensor(x, "foldiak_x")
        with fp32_context(x.device):
            xf = x.float()
            rms = self._rms_scale(xf)
            q = self.feedforward_q.to(xf.device)
            w = self.lateral_w.to(xf.device)
            t_scaled = self.thresholds.to(xf.device) * rms
            drive = xf @ q.transpose(0, 1) - t_scaled
            z = torch.relu(drive)
            for _ in range(self.settle_steps):
                z_next = torch.relu(drive - z @ w.transpose(0, 1))
                rel = float((z_next - z).norm().item()) / (float(z.norm().item()) + 1e-6)
                z = z_next
                if rel <= 1e-4:
                    break
        return z.to(x.dtype)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.feedforward_q.to(device=z.device, dtype=z.dtype)

    @torch.no_grad()
    def anti_hebbian_step(
        self, x: torch.Tensor, lr_w: float = 0.05, lr_t: float = 0.05, lr_q: float = 0.05
    ) -> FoldiakStepMetrics:
        """Scale-invariant Földiák update with ||W||_2 < 0.95 contraction guard (stable at scale=100)."""
        with fp32_context(x.device):
            xf = x.float()
            z = self.encode(xf)
            active = (z > 0.0).float()
            p = self.target_rate
            coact = (active.transpose(0, 1) @ active) / max(1, xf.size(0))
            w_new = (self.lateral_w.to(xf.device) + lr_w * (coact - p * p)).clamp_min(0.0)
            w_new = 0.5 * (w_new + w_new.transpose(0, 1))
            w_new.fill_diagonal_(0.0)
            spec = float(torch.linalg.matrix_norm(w_new, ord=2).item())
            if spec >= 0.95:
                w_new = w_new * (0.90 / spec)
                spec = float(torch.linalg.matrix_norm(w_new, ord=2).item())
            self.lateral_w.copy_(w_new.to(self.lateral_w.device))

            mean_rate_vec = active.mean(dim=0)
            t_new = self.thresholds.to(xf.device) + lr_t * (mean_rate_vec - p)
            self.thresholds.copy_(t_new.to(self.thresholds.device))

            # Scale-invariant normalized Hebbian step: lr_q / mean(||z||^2) prevents divergence at scale=100
            err = xf - self.decode(z)
            z_energy = float(z.square().sum(dim=1).mean().clamp_min(1e-3).item())
            eff_lr = lr_q / z_energy
            q_new = self.feedforward_q.to(xf.device) + eff_lr * (z.transpose(0, 1) @ err) / max(1, xf.size(0))
            q_new = q_new / q_new.norm(dim=1, keepdim=True).clamp_min(1e-6)
            self.feedforward_q.copy_(q_new.to(self.feedforward_q.device))

            x_hat = self.decode(z)
            ss_res = float((xf - x_hat).square().sum().item())
            ss_tot = float((xf - xf.mean(dim=0, keepdim=True)).square().sum().clamp_min(1e-8).item())
            r2 = 1.0 - ss_res / ss_tot
            dead_frac = float((mean_rate_vec < 1e-6).float().mean().item())
        return FoldiakStepMetrics(float(mean_rate_vec.mean().item()), spec, r2, dead_frac)
