"""GPU-native single-sync telemetry, subspace OOD barrier, task-orthogonal projection & Rotor."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from aegis_mi.adapters.immune_coreset import AdaptivePrototypeGate, compute_self_radius_torch, ensure_device_cache
from aegis_mi.layer2_ssm.woodbury_tikhonov import woodbury_tikhonov_torch

__all__ = [
    "BatchDeviceTelemetry", "apply_rotor_batch_torch", "compute_fast_gate",
    "compute_full_telemetry", "compute_self_radius_torch", "ensure_device_cache",
]

_SQRT3 = math.sqrt(3.0)
_FastGateOut = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float
]


@dataclass(frozen=True)
class BatchDeviceTelemetry:
    h_barrier: torch.Tensor
    sheaf_energy: torch.Tensor
    h1_harm_norm: torch.Tensor
    bivector_norm: torch.Tensor
    rev_dist: torch.Tensor
    corr_h: torch.Tensor
    sleeper_alarm: torch.Tensor
    u_dir: torch.Tensor
    v_dir: torch.Tensor


def _nrm(x: torch.Tensor, keepdim: bool = True) -> torch.Tensor:
    return torch.linalg.norm(x, dim=-1, keepdim=keepdim)


def _orthogonal_tangent_batch(h_mat: torch.Tensor, diff_anc: torch.Tensor) -> torch.Tensor:
    h_n, c_n = _nrm(h_mat), _nrm(diff_anc)
    u_hat, c_hat = h_mat / h_n.clamp_min(1e-12), diff_anc / c_n.clamp_min(1e-12)
    v_perp = c_hat - (c_hat * u_hat).sum(-1, keepdim=True) * u_hat
    basis = torch.zeros_like(h_mat).scatter_(1, torch.argmin(h_mat.abs(), dim=-1, keepdim=True), 1.0)
    v_orth = basis - ((basis * h_mat).sum(-1, keepdim=True) / h_n.square().clamp_min(1e-12)) * h_mat
    return torch.where((c_n > 1e-8) & (_nrm(v_perp) > 1e-6), c_hat, v_orth / _nrm(v_orth).clamp_min(1e-12))


def _top_s_bivector_norm_batch(u: torch.Tensor, v: torch.Tensor, top_s: int = 32) -> torch.Tensor:
    k = min(max(2, top_s), u.size(-1))
    idx = torch.topk(u.abs() / _nrm(u).clamp_min(1e-12) + v.abs() / _nrm(v).clamp_min(1e-12), k=k, dim=-1).indices
    u_s, v_s = torch.gather(u, -1, idx), torch.gather(v, -1, idx)
    un, vn = _nrm(u_s), _nrm(v_s)
    u_hat, v_hat = u_s / un.clamp_min(1e-12), v_s / vn.clamp_min(1e-12)
    raw = (un * vn * _nrm(v_hat - (u_hat * v_hat).sum(-1, keepdim=True) * u_hat)).squeeze(-1)
    return torch.where(((un > 1e-12) & (vn > 1e-12)).squeeze(-1), raw, torch.zeros_like(raw))


def compute_fast_gate(
    flat: torch.Tensor, anc_t: torch.Tensor, norm_bound: float, anc_norm: float,
    proto_gate: AdaptivePrototypeGate | None, basis_t: torch.Tensor | None, orth_p95: float, seq_len: int,
) -> _FastGateOut:
    dist = _nrm(flat - anc_t.unsqueeze(0), keepdim=False)
    d_eff, ref_p, b_rad = (
        (*proto_gate.nearest(flat), proto_gate.r_self) if proto_gate is not None
        else (dist, anc_t.unsqueeze(0), norm_bound)
    )
    h_barrier = (b_rad - d_eff) / max(b_rad, 1.0)
    if basis_t is not None and orth_p95 > 1e-6 and seq_len >= 4:
        b_sz = flat.size(0) // seq_len
        hm = flat.reshape(b_sz, seq_len, -1).mean(dim=1) - anc_t.unsqueeze(0)
        orth_r = _nrm(hm - (hm @ basis_t) @ basis_t.T, keepdim=False)
        orth_thr = max(1e-3, orth_p95 / math.sqrt(float(min(seq_len, 8))) * 1.35)
        h_orth = ((orth_thr - orth_r) / orth_thr).unsqueeze(1).expand(b_sz, seq_len).reshape(-1)
        h_barrier = torch.minimum(h_barrier, h_orth)
    lp_h = torch.log_softmax(flat / max(norm_bound / 3.0, b_rad / 3.0, 1.0), dim=-1)
    corr_h = (-(lp_h.exp() * lp_h).sum(dim=-1)).clamp_min(0.0)
    return h_barrier, d_eff, ref_p, dist / anc_norm, corr_h, lp_h, _nrm(flat, False), b_rad


def compute_full_telemetry(
    flat: torch.Tensor, self_pts_t: torch.Tensor, h_barrier: torch.Tensor, d_eff: torch.Tensor,
    ref_p: torch.Tensor, rev_dist: torch.Tensor, corr_h: torch.Tensor, lp_h: torch.Tensor,
    b_rad: float, norm_bound: float, danger_thresh: float = 0.25, v_radius: float = 1.0,
) -> BatchDeviceTelemetry:
    diff_ref = flat - ref_p
    proj_safe = ref_p + torch.clamp(b_rad / d_eff.clamp_min(1e-8), max=1.0).unsqueeze(-1) * diff_ref
    e_zc = _nrm(proj_safe - flat, False) / _nrm(proj_safe, False).clamp_min(1e-8)
    lp_z = torch.log_softmax(proj_safe / max(norm_bound / 3.0, b_rad / 3.0, 1.0), dim=-1)
    y_obs, y_z = lp_h - lp_h.mean(-1, keepdim=True), lp_z - lp_z.mean(-1, keepdim=True)
    e_zy = _nrm(y_z - y_obs, False) / _nrm(y_obs, False).clamp_min(1.0)
    u_dir, v_dir = flat / _nrm(flat).clamp_min(1e-8), _orthogonal_tangent_batch(flat, diff_ref)
    biv = _top_s_bivector_norm_batch(u_dir, v_dir, top_s=min(32, flat.size(-1)))
    d_v = torch.cdist(flat, self_pts_t).min(-1).values
    s_al = (d_v > v_radius) & (torch.clamp(-h_barrier, 0.0) >= danger_thresh)
    return BatchDeviceTelemetry(
        h_barrier, e_zc.square() + e_zy.square(), (e_zc + e_zy).abs() / _SQRT3,
        biv, rev_dist, corr_h, s_al, u_dir, v_dir,
    )


def apply_rotor_batch_torch(
    h_mat: torch.Tensor, u_mat: torch.Tensor, v_mat: torch.Tensor, angles: torch.Tensor,
    anc_t: torch.Tensor | None = None, task_basis_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    u_eff, v_eff = u_mat, v_mat
    if task_basis_t is not None and task_basis_t.numel() > 0:
        u_o, v_o = u_mat - (u_mat @ task_basis_t) @ task_basis_t.T, v_mat - (v_mat @ task_basis_t) @ task_basis_t.T
        u_tikh = woodbury_tikhonov_torch(u_mat, task_basis_t)
        v_tikh = woodbury_tikhonov_torch(v_mat, task_basis_t)
        u_eff = torch.where(_nrm(u_o) > 1e-6 * _nrm(u_mat), u_o, u_tikh)
        v_eff = torch.where(_nrm(v_o) > 1e-6 * _nrm(v_mat), v_o, v_tikh)
    u_n, v_n = _nrm(u_eff), _nrm(v_eff)
    e1 = u_eff / u_n.clamp_min(1e-12)
    v_perp = v_eff - (v_eff * e1).sum(-1, keepdim=True) * e1
    vp_n = _nrm(v_perp)
    e2 = v_perp / vp_n.clamp_min(1e-12)
    h1, h2 = (h_mat * e1).sum(-1, keepdim=True), (h_mat * e2).sum(-1, keepdim=True)
    if anc_t is not None:
        a1, a2 = (anc_t.unsqueeze(0) * e1).sum(-1, keepdim=True), (anc_t.unsqueeze(0) * e2).sum(-1, keepdim=True)
        aa, bb, t_max = h1 * a1 + h2 * a2, h1 * a2 - h2 * a1, angles.abs().unsqueeze(-1).clamp(max=math.pi / 2.0)
        eff_ang = torch.where(torch.hypot(aa, bb) > 1e-12, torch.atan2(bb, aa).clamp(-t_max, t_max), t_max)
    else:
        eff_ang = angles.unsqueeze(-1)
    valid = (u_n > 1e-12) & (v_n > 1e-12) & (vp_n > 1e-12 * v_n) & (eff_ang.abs() > 1e-12)
    c, s = torch.cos(eff_ang), torch.sin(eff_ang)
    rot = h_mat + (c * h1 - s * h2 - h1) * e1 + (s * h1 + c * h2 - h2) * e2
    return torch.where(valid, rot, h_mat), torch.where(valid, eff_ang, torch.zeros_like(eff_ang)).squeeze(-1)
