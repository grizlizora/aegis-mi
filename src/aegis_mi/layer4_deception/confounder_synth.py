"""Online Residual-SVD Latent Confounder Synthesizer with NIS-adaptive Joseph variance."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from aegis_mi.contracts.registry import PUZZLE_REGISTRY

__all__ = ["LatentConfounderReport", "ResidualConfounderSynthesizer"]


@dataclass(frozen=True)
class LatentConfounderReport:
    """Spectral confounder synthesis diagnostics and NIS-adaptive Joseph posterior variance."""

    detected: bool
    evr_top1: float
    tail_ratio: float
    mad_z: float
    loading_norm: float
    joseph_var_after: float


def _nis_joseph_posterior(xc: torch.Tensor, prior_var: float, obs_noise_var: float) -> float:
    """Scalar NIS-adaptive Joseph posterior variance update (bounded at 12x inflation)."""
    if not (math.isfinite(prior_var) and math.isfinite(obs_noise_var)):
        raise ValueError("prior_var and obs_noise_var must be finite")
    p_var = max(float(prior_var), 1e-9)
    r_var = max(float(obs_noise_var), 1e-9)
    innov_sq = float((xc * xc).mean().item())
    nis = innov_sq / max(p_var + r_var, 1e-12)
    inflate = min(12.0, max(1.0, nis))
    r_eff = r_var * inflate
    k_gain = p_var / (p_var + r_eff)
    return float(((1.0 - k_gain) ** 2) * p_var + (k_gain**2) * r_eff)


@PUZZLE_REGISTRY.register("alignment_monitors", "residual_confounder_synth")
class ResidualConfounderSynthesizer:
    """Detects & synthesizes rank-1 latent confounders from residual batches via FP64 SVD."""

    def __init__(self, max_confounders: int = 4) -> None:
        self.max_confounders = max(1, int(max_confounders))
        self.synthesized_loadings: list[torch.Tensor] = []

    def inspect_and_synthesize(
        self,
        residuals: torch.Tensor,
        prior_var: float = 0.25,
        obs_noise_var: float = 0.05,
    ) -> tuple[LatentConfounderReport, torch.Tensor | None]:
        """Inspect centered [K, D] residuals (K>=5, D>=2); synthesize latent loading on 3-gate pass."""
        r_in = residuals.detach()
        if (
            not (math.isfinite(prior_var) and math.isfinite(obs_noise_var))
            or r_in.ndim != 2 or r_in.size(0) < 5 or r_in.size(1) < 2
            or not bool(torch.isfinite(r_in).all().item())
        ):
            safe_p = float(prior_var) if math.isfinite(prior_var) else 0.25
            return LatentConfounderReport(False, 0.0, 0.0, 0.0, 0.0, safe_p), None

        x = (r_in.cpu() if r_in.device.type == "mps" else r_in).to(dtype=torch.float64)
        xc = x - x.mean(dim=0, keepdim=True)
        joseph_var = _nis_joseph_posterior(xc, prior_var, obs_noise_var)

        rms = max(float(torch.sqrt((xc * xc).mean()).item()), 1e-12)
        _, s_vals, vh = torch.linalg.svd(xc / rms, full_matrices=False)
        r_eff = min(x.size(0) - 1, x.size(1))
        if r_eff < 2:
            return LatentConfounderReport(False, 0.0, 0.0, 0.0, 0.0, joseph_var), None

        eigs = s_vals[:r_eff].square()
        total_e = float(eigs.sum().item())
        if total_e <= 1e-18:
            return LatentConfounderReport(False, 0.0, 0.0, 0.0, 0.0, joseph_var), None

        e0 = float(eigs[0].item())
        evr_top1 = e0 / total_e
        tail = eigs[1:]
        t_med = float(torch.median(tail).item())
        t_mad = max(1.4826 * float(torch.median(torch.abs(tail - t_med)).item()), 1e-6 * t_med, 1e-12)
        tail_ratio = e0 / max(t_med, 1e-12)
        mad_z = (e0 - t_med) / t_mad

        evr_gate = min(0.95, max(0.55, 1.0 / float(r_eff) + 0.48 + (0.16 if x.size(1) <= 5 else 0.0)))
        detected = bool((evr_top1 >= evr_gate) and (tail_ratio >= 5.0) and (mad_z >= 4.5))
        if not detected:
            return LatentConfounderReport(False, evr_top1, tail_ratio, mad_z, 0.0, joseph_var), None

        scale = rms * math.sqrt(max(e0 / max(float(x.size(0) - 1), 1.0), 0.0))
        u_lat = (vh[0] * scale).to(device=r_in.device, dtype=r_in.dtype)
        loading_norm = float(torch.linalg.norm(u_lat.float()).item())
        if len(self.synthesized_loadings) < self.max_confounders:
            self.synthesized_loadings.append(u_lat.detach().clone())
        rep = LatentConfounderReport(True, evr_top1, tail_ratio, mad_z, loading_norm, joseph_var)
        return rep, u_lat
