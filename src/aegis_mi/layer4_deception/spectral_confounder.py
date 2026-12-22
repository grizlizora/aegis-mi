"""4-Guard Delocalized SVD Confounder (EVT + IPR) & Kuramoto XY Frustration (repulsive-safe)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from aegis_mi.contracts.registry import PUZZLE_REGISTRY


@dataclass(frozen=True)
class ConfounderReport:
    """4-Guard Delocalized SVD Confounder verdict (EVT threshold + IPR guard)."""

    dom_ratio: float
    gap_ratio: float
    mad_z: float
    coherence_linf: float
    confounder_detected: bool


@dataclass(frozen=True)
class KuramotoReport:
    """Kuramoto XY phase coherence R and signed-graph frustration index."""

    order_parameter_r: float
    mean_phase_rad: float
    frustration_index: float
    goal_conflict_detected: bool


@PUZZLE_REGISTRY.register("alignment_monitors", "delocalized_svd_confounder")
def delocalized_svd_confounder_audit(residuals: np.ndarray) -> ConfounderReport:
    """4-Guard SVD Confounder across [T, M] multi-layer residuals with EVT & IPR guards."""
    mat = np.asarray(residuals, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 4 or mat.shape[1] < 2 or not np.all(np.isfinite(mat)):
        raise ValueError("residuals must be finite 2D [T>=4, M>=2] array")
    centered = mat - mat.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    s_sq = s * s
    total_energy = float(np.sum(s_sq))
    if total_energy <= 1e-18:
        return ConfounderReport(0.0, 0.0, 0.0, 1.0, False)
    dom_ratio = float(s_sq[0] / total_energy)
    gap_ratio = float(s[0] / max(float(s[1]) if s.size > 1 else 1e-12, 1e-12))
    v0 = vt[0]
    coherence = float(np.max(np.abs(v0)))
    ipr = float(np.sum(v0**4))  # Inverse Participation Ratio: 1.0 localized, 1/M delocalized
    proj = u[:, 0] * s[0]
    med = float(np.median(proj))
    mad = max(float(np.median(np.abs(proj - med))), 1e-6)
    mad_z = float(np.max(np.abs(proj - med)) / (1.4826 * mad))
    evt_thresh = max(2.5, math.sqrt(2.0 * math.log(2.0 * float(mat.shape[0]))))
    detected = (
        (dom_ratio > 0.62)
        and (gap_ratio > 1.8)
        and (mad_z > evt_thresh)
        and (coherence < 0.96)
        and (ipr < 0.85)
    )
    return ConfounderReport(dom_ratio, gap_ratio, mad_z, coherence, detected)


@PUZZLE_REGISTRY.register("alignment_monitors", "kuramoto_xy_frustration")
def kuramoto_xy_frustration(
    phases: np.ndarray,
    signed_couplings: np.ndarray | None = None,
    conflict_r_threshold: float = 0.45,
) -> KuramotoReport:
    """Compute Kuramoto order parameter R and signed XY frustration (handles repulsive J_ij < 0)."""
    th = np.asarray(phases, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(th)):
        return KuramotoReport(0.0, 0.0, 1.0, True)
    clean = th
    if clean.size < 2:
        raise ValueError("Need at least 2 finite phase angles for Kuramoto XY analysis")
    z = np.mean(np.exp(1j * clean))
    r_val = float(np.abs(z))
    psi = float(np.angle(z))
    if signed_couplings is not None:
        j_full = np.asarray(signed_couplings, dtype=np.float64)
        if j_full.shape != (th.size, th.size):
            raise ValueError("signed_couplings must be [N, N] matching phases")
        j_mat = j_full.copy()
        if not np.all(np.isfinite(j_mat)):
            raise ValueError("Non-finite entries in signed_couplings")
        np.fill_diagonal(j_mat, 0.0)
        diff = clean[:, None] - clean[None, :]
        weight_sum = float(np.sum(np.abs(j_mat)))
        if weight_sum <= 1e-12:
            frust = 1.0 - r_val
        else:
            aligned = float(np.sum(j_mat * np.cos(diff))) / weight_sum
            frust = float(np.clip(0.5 * (1.0 - aligned), 0.0, 1.0))
        # When signed couplings exist, satisfied repulsive pairs (J<0, dtheta=pi) have low R yet frust==0!
        conflict = frust > 0.55
    else:
        frust = float(np.clip(1.0 - r_val, 0.0, 1.0))
        conflict = r_val < conflict_r_threshold
    return KuramotoReport(r_val, psi, frust, conflict)
