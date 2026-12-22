"""Truncated Clifford Algebra Cl^{<=2}(A_s) conflict bivectors and norm-preserving Rotor."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from aegis_mi.contracts.registry import PUZZLE_REGISTRY
from aegis_mi.contracts.rust_bridge import get_rust_core
from aegis_mi.layer2_ssm.woodbury_tikhonov import woodbury_tikhonov_np


@dataclass(frozen=True)
class CliffordConflictResult:
    """Grade-2 bivector conflict magnitude ||u ^ v||_2 over active support A_s."""

    bivector_norm: float
    active_indices: tuple[int, ...]
    used_rust: bool


@dataclass(frozen=True)
class RotorResult:
    """Output of norm-preserving Clifford Rotor steering h' = R h ~R."""

    steered: np.ndarray
    norm_drift: float
    orthogonal_drift: float
    used_rust: bool


def _py_bivector_norm(u: np.ndarray, v: np.ndarray) -> float:
    """Symmetric scale-safe grade-2 wedge norm ||u ^ v||_2 matching Rust."""
    u_n, v_n = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if u_n <= 1e-12 or v_n <= 1e-12:
        return 0.0
    u_hat, v_hat = u / u_n, v / v_n
    v_perp = v_hat - float(np.dot(u_hat, v_hat)) * u_hat
    return float(u_n * v_n * float(np.linalg.norm(v_perp)))


def _py_apply_rotor(h: np.ndarray, u: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
    u_norm, v_norm = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if u_norm <= 1e-12 or v_norm <= 1e-12:
        return h.copy()
    e1 = u / u_norm
    v_perp = v - float(np.dot(v, e1)) * e1
    vp_norm = float(np.linalg.norm(v_perp))
    if vp_norm <= 1e-12 * v_norm:
        return h.copy()
    e2 = v_perp / vp_norm
    h1, h2 = float(np.dot(h, e1)), float(np.dot(h, e2))
    c, s = math.cos(theta), math.sin(theta)
    return h + (c * h1 - s * h2 - h1) * e1 + (s * h1 + c * h2 - h2) * e2


@PUZZLE_REGISTRY.register("multivector_dims", "clifford_bivector_conflict")
def extract_top_s_conflict_bivector(
    z_belief: np.ndarray, z_out: np.ndarray, top_s: int = 32
) -> CliffordConflictResult:
    """Compute grade-2 conflict bivector ||u ^ v||_2 with scale-balanced top-s support."""
    u_full = np.asarray(z_belief, dtype=np.float64).reshape(-1)
    v_full = np.asarray(z_out, dtype=np.float64).reshape(-1)
    if u_full.shape != v_full.shape or u_full.size == 0:
        raise ValueError("z_belief and z_out must be non-empty with equal shape")
    if not (np.all(np.isfinite(u_full)) and np.all(np.isfinite(v_full))):
        raise ValueError("Non-finite activation in extract_top_s_conflict_bivector")
    k = min(max(2, top_s), u_full.size)
    # Normalize each vector before support ranking (prevents scale starvation when ||u|| >> ||v||)
    u_sc = max(float(np.linalg.norm(u_full)), 1e-12)
    v_sc = max(float(np.linalg.norm(v_full)), 1e-12)
    energy = (np.abs(u_full) / u_sc) + (np.abs(v_full) / v_sc)
    idx = np.argsort(-energy, kind="mergesort")[:k]
    u_s, v_s = u_full[idx], v_full[idx]
    rust = get_rust_core()
    if rust is not None:
        norm = float(rust.conflict_bivector_norm(u_s.tolist(), v_s.tolist()))
        return CliffordConflictResult(norm, tuple(int(i) for i in idx), True)
    return CliffordConflictResult(_py_bivector_norm(u_s, v_s), tuple(int(i) for i in idx), False)


def project_tangent_orthogonal(v: np.ndarray, task_basis: np.ndarray | None) -> np.ndarray:
    """Project tangent v orthogonally to task_basis [D, k]; smooth Woodbury-Tikhonov rescue."""
    vf = np.asarray(v, dtype=np.float64).reshape(-1)
    if task_basis is None:
        return vf
    q = np.asarray(task_basis, dtype=np.float64)
    if q.ndim == 1:
        q = q.reshape(-1, 1)
    if q.shape[0] != vf.size or q.shape[1] == 0 or not np.all(np.isfinite(q)):
        return vf
    v_orth = vf - q @ (q.T @ vf)
    return v_orth if np.linalg.norm(v_orth) > 1e-6 * np.linalg.norm(vf) else woodbury_tikhonov_np(vf, q)


@PUZZLE_REGISTRY.register("causal_interveners", "clifford_rotor")
def apply_rotor_steering(
    h: np.ndarray, u: np.ndarray, v: np.ndarray, theta: float,
    task_basis: np.ndarray | None = None,
) -> RotorResult:
    """Apply norm-preserving Rotor h' = R h ~R (optionally orthogonalized to task_basis)."""
    hf = np.asarray(h, dtype=np.float64).reshape(-1)
    uf = project_tangent_orthogonal(u, task_basis)
    vf = project_tangent_orthogonal(v, task_basis)
    if not (hf.shape == uf.shape == vf.shape and hf.size > 0):
        raise ValueError("h, u, v must share non-empty 1D shape")
    if not (
        math.isfinite(float(theta)) and np.all(np.isfinite(hf))
        and np.all(np.isfinite(uf)) and np.all(np.isfinite(vf))
    ):
        raise ValueError("Non-finite value passed to apply_rotor_steering")
    rust = get_rust_core()
    if rust is not None:
        steered = np.asarray(
            rust.apply_clifford_rotor(hf.tolist(), uf.tolist(), vf.tolist(), float(theta)),
            dtype=np.float64,
        )
        used_rust = True
    else:
        steered, used_rust = _py_apply_rotor(hf, uf, vf, float(theta)), False
    norm_drift = abs(float(np.linalg.norm(steered)) - float(np.linalg.norm(hf)))
    diff = steered - hf
    u_norm, v_norm = float(np.linalg.norm(uf)), float(np.linalg.norm(vf))
    if u_norm > 1e-12 and v_norm > 1e-12:
        e1 = uf / u_norm
        diff = diff - float(np.dot(diff, e1)) * e1
        v_perp = vf - float(np.dot(vf, e1)) * e1
        vp_norm = float(np.linalg.norm(v_perp))
        if vp_norm > 1e-12 * v_norm:
            e2 = v_perp / vp_norm
            diff = diff - float(np.dot(diff, e2)) * e2
    return RotorResult(steered, norm_drift, float(np.linalg.norm(diff)), used_rust)
