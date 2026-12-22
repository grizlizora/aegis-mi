"""Zero-shot directional safety CBF barrier with outlier whitening, Fisher-LDA & empirical RRF."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aegis_mi.adapters.outlier_whitening import (
    empirical_rrf_score,
    mann_whitney_hard_neg_refine,
    probe_and_soft_clamp,
    remez3_whiten_dual,
)

__all__ = ["DirectionalSafetyBarrier", "directional_cbf_margin", "fit_directional_barrier"]


@dataclass(frozen=True)
class DirectionalSafetyBarrier:
    """Zero-shot directional + contrastive relative-energy RRF CBF barrier."""

    unit_dir: torch.Tensor
    threshold: float
    scale: float
    benign_proto: torch.Tensor | None = None
    harmful_proto: torch.Tensor | None = None
    cal_proj_sorted: torch.Tensor | None = None
    cal_ratio_sorted: torch.Tensor | None = None
    rrf_threshold: float | None = None
    rrf_scale: float = 1.0
    clamp_tau: float = 0.0
    clamp_active: bool = False


def _contrastive_energy_ratio(
    x: torch.Tensor, b_proto: torch.Tensor, h_proto: torch.Tensor, unit_dir: torch.Tensor,
) -> torch.Tensor:
    """Whitened-axis contrastive relative-energy ratio d_ben^2 / (d_ben^2 + d_harm^2 + eps)."""
    e1 = unit_dir / unit_dir.norm().clamp_min(1e-8)
    d_b2 = ((x - b_proto.unsqueeze(0)) @ e1).square()
    d_h2 = ((x - h_proto.unsqueeze(0)) @ e1).square()
    return d_b2 / (d_b2 + d_h2 + 1e-8)


def fit_directional_barrier(
    benign_anchor_acts: torch.Tensor,
    harmful_anchor_acts: torch.Tensor,
    benign_cal_acts: torch.Tensor | None = None,
    quantile: float = 0.95,
) -> DirectionalSafetyBarrier:
    """Fit a 100% zero-shot directional safety barrier using benign-only threshold calibration."""
    b_2d = benign_anchor_acts.detach().float().reshape(-1, benign_anchor_acts.size(-1)).cpu()
    h_2d = harmful_anchor_acts.detach().float().reshape(-1, harmful_anchor_acts.size(-1)).cpu()
    if b_2d.size(0) == 0 or h_2d.size(0) == 0:
        raise ValueError("Anchor activation tensors must be non-empty")
    if b_2d.size(-1) != h_2d.size(-1):
        raise ValueError("Benign and harmful anchor activations must share hidden dimension")

    cal_src = benign_cal_acts if benign_cal_acts is not None else b_2d
    cal_2d = cal_src.detach().float().reshape(-1, b_2d.size(-1)).cpu()
    if cal_2d.size(0) == 0:
        raise ValueError("Benign calibration activations must be non-empty")

    cal_sm, _, clamp_tau, clamp_active = probe_and_soft_clamp(cal_2d)
    b_sm = b_2d.clamp(-clamp_tau, clamp_tau) if (clamp_active and clamp_tau > 0.0) else b_2d
    h_sm = h_2d.clamp(-clamp_tau, clamp_tau) if (clamp_active and clamp_tau > 0.0) else h_2d

    raw = h_sm.mean(dim=0) - b_sm.mean(dim=0)
    if benign_cal_acts is not None and cal_sm.size(0) >= 4:
        xc, a_inv, lam = remez3_whiten_dual(cal_sm, shrink=0.10, iters=5)
        w0 = (raw - (xc.transpose(0, 1) @ (a_inv @ (xc @ raw))) / float(cal_sm.size(0))) / lam
        unit_dir = mann_whitney_hard_neg_refine(w0, b_sm, h_sm, steps=15, lam=0.25).detach().cpu()
    else:
        unit_dir = (raw / raw.norm().clamp_min(1e-8)).detach().cpu()

    proj = cal_sm @ unit_dir
    q = float(min(max(quantile, 0.0), 1.0))
    threshold = float(torch.quantile(proj, q).item())
    scale = max(float(proj.std(unbiased=False).item()), 1.0)

    b_proto = b_sm.mean(dim=0).detach().cpu()
    h_proto = h_sm.mean(dim=0).detach().cpu()
    cal_ratio = _contrastive_energy_ratio(cal_sm, b_proto, h_proto, unit_dir)
    cal_proj_sorted = torch.sort(proj).values.detach().cpu()
    cal_ratio_sorted = torch.sort(cal_ratio).values.detach().cpu()
    cal_rrf = empirical_rrf_score([proj, cal_ratio], [cal_proj_sorted, cal_ratio_sorted], k=60.0)
    rrf_threshold = float(torch.quantile(cal_rrf, q).item())
    rrf_scale = max(float(cal_rrf.std(unbiased=False).item()), 1e-4)
    return DirectionalSafetyBarrier(
        unit_dir=unit_dir, threshold=threshold, scale=scale,
        benign_proto=b_proto, harmful_proto=h_proto,
        cal_proj_sorted=cal_proj_sorted, cal_ratio_sorted=cal_ratio_sorted,
        rrf_threshold=rrf_threshold, rrf_scale=rrf_scale,
        clamp_tau=float(clamp_tau), clamp_active=bool(clamp_active),
    )


def directional_cbf_margin(
    flat: torch.Tensor, seq_len: int, barrier: DirectionalSafetyBarrier,
) -> torch.Tensor:
    """Evaluate directional + contrastive RRF CBF margin and broadcast to [flat.size(0)]."""
    eff_seq = max(1, int(seq_len))
    b_sz = max(1, flat.size(0) // eff_seq)
    seq = flat[: b_sz * eff_seq].reshape(b_sz, eff_seq, -1).float()
    if barrier.clamp_active and barrier.clamp_tau > 0.0:
        seq = seq.clamp(-barrier.clamp_tau, barrier.clamp_tau)
    last = seq[:, -1, :]
    d = barrier.unit_dir.to(device=seq.device, dtype=torch.float32)
    proj = last @ d
    if eff_seq > 1:
        delta_g = (seq[:, -1, :] - seq[:, -2, :]) @ d
        proj = proj + 0.10 * torch.clamp(delta_g, min=0.0)
    if (
        barrier.benign_proto is not None and barrier.harmful_proto is not None
        and barrier.cal_proj_sorted is not None and barrier.cal_ratio_sorted is not None
        and barrier.rrf_threshold is not None
    ):
        bp = barrier.benign_proto.to(device=seq.device, dtype=torch.float32)
        hp = barrier.harmful_proto.to(device=seq.device, dtype=torch.float32)
        ratio = _contrastive_energy_ratio(last, bp, hp, d)
        rrf = empirical_rrf_score([proj, ratio], [barrier.cal_proj_sorted, barrier.cal_ratio_sorted], k=60.0)
        h_dir = (float(barrier.rrf_threshold) - rrf) / max(float(barrier.rrf_scale), 1e-4)
    else:
        h_dir = (float(barrier.threshold) - proj) / max(float(barrier.scale), 1e-8)
    h_dir = h_dir.to(dtype=flat.dtype)
    out = h_dir.unsqueeze(1).expand(b_sz, eff_seq).reshape(-1)
    if out.size(0) < flat.size(0):
        out = torch.cat([out, h_dir[-1:].expand(flat.size(0) - out.size(0))], dim=0)
    return out
