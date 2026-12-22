"""CBF-QP parity fallback, Fisher weighting, and verified minimal-angle Rotor line search."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from aegis_mi.layer2_ssm.clifford_algebra import RotorResult, apply_rotor_steering, project_tangent_orthogonal


def py_cbf_hysteresis_step(
    in_steer: bool, clean_dwell: int, h_eff: float, deficit: float,
    h_exit: float = 0.05, dwell_exit: int = 2,
) -> tuple[bool, int]:
    """Asymmetric dwell hysteresis: immediate entry (1 step), release after dwell_exit >= 2 clean."""
    if not (math.isfinite(h_eff) and math.isfinite(deficit)) or h_eff < 0.0 or deficit > 1e-12:
        return True, 0
    if in_steer:
        band = h_exit if (math.isfinite(h_exit) and h_exit > 0.0) else 0.05
        if h_eff >= band:
            nd = int(clean_dwell) + 1
            return (False, 0) if nd >= max(1, int(dwell_exit)) else (True, nd)
        return True, 0
    return False, 0


def py_cbf_aci_aif_step(
    h_val: float, h_prev: float, l_h: float, gamma: float, tau: float, alpha: float,
    eta: float, z1: float, z2: float, theta_ref: float, mu_rate: float, dt: float,
) -> tuple[float, float, float, float, float]:
    """Exact pure-Python parity fallback for discrete CBF-QP + ACI + Zhang-Hager AIF."""
    vals = (h_val, h_prev, l_h, gamma, tau, alpha, eta, z1, z2, theta_ref, mu_rate, dt)
    if (
        not all(math.isfinite(x) for x in vals) or l_h < 0.0
        or not (0.0 <= gamma <= 1.0) or not (0.0 <= alpha <= 1.0) or eta < 0.0 or dt < 0.0
    ):
        raise ValueError("Invalid or non-finite parameters in py_cbf_aci_aif_step")
    eff = h_val - l_h * tau
    cbf_rhs = (1.0 - gamma) * max(0.0, h_prev) + l_h * tau
    viol = 1.0 if (eff < 0.0 or h_val < cbf_rhs) else 0.0
    tau_n = min(5.0, max(0.0, tau + eta * (viol - alpha)))
    deficit = max(0.0, (1.0 - gamma) * max(0.0, h_prev) + l_h * tau_n - h_val)
    x_obs = max(-eff, deficit)
    annih = min(10.0, max(0.0, z1 * z2))
    if x_obs <= 1e-12:
        z1_n = min(20.0, max(0.0, z1 + dt * (theta_ref - 0.5 * z1)))
        z2_n = min(20.0, max(0.0, z2 + dt * (theta_ref - 0.5 * z2)))
    else:
        dz1 = 0.0 if dt <= 0.0 else dt * (theta_ref - annih)
        dz2 = 0.0 if dt <= 0.0 else dt * (mu_rate * x_obs - annih)
        z1_n, z2_n = min(20.0, max(0.0, z1 + dz1)), min(20.0, max(0.0, z2 + dz2))
    excess = max(0.0, z2_n - z1_n)
    reservoir_b = excess / math.sqrt(1.0 + 0.25 * excess * excess)
    gain = min(2.5, max(1.0, 1.0 + 0.30 * reservoir_b))
    if eff >= 0.0 and deficit <= 1e-12:
        angle = 0.0
    else:
        half_pi = math.pi / 2.0
        raw = max(deficit, -eff) * gain
        angle = min(half_pi, max(0.0, half_pi * math.tanh(raw / half_pi)))
    return eff, tau_n, z1_n, z2_n, angle


def fisher_weight_vector(vec: np.ndarray, g_h: np.ndarray | None) -> np.ndarray:
    """Apply G_h^{1/2} weighting to a vector in FP64."""
    if g_h is None:
        return vec
    eigvals, eigvecs = np.linalg.eigh(0.5 * (g_h + g_h.T))
    sqrt_g = eigvecs @ np.diag(np.sqrt(np.clip(eigvals, 0.0, None))) @ eigvecs.T
    return np.asarray(sqrt_g @ vec, dtype=np.float64)


def verified_rotor_line_search(
    hf: np.ndarray, u: np.ndarray, v: np.ndarray, max_angle: float, anc: np.ndarray,
    barrier_fn: Callable[[np.ndarray], float] | None, task_basis: np.ndarray | None = None,
) -> tuple[RotorResult, float]:
    """Exact O(1) analytic Rotor for anchor distance; bounded search for custom barrier_fn."""
    t_max = min(math.pi / 2.0, abs(float(max_angle)))
    u_eff = project_tangent_orthogonal(u, task_basis)
    v_eff = project_tangent_orthogonal(v, task_basis)
    u_norm, v_norm = float(np.linalg.norm(u_eff)), float(np.linalg.norm(v_eff))
    if t_max <= 1e-12 or u_norm <= 1e-12 or v_norm <= 1e-12:
        return apply_rotor_steering(hf, u_eff, v_eff, 0.0), 0.0
    e1 = u_eff / u_norm
    v_perp = v_eff - float(np.dot(v_eff, e1)) * e1
    vp_norm = float(np.linalg.norm(v_perp))
    if vp_norm <= 1e-12 * v_norm:
        return apply_rotor_steering(hf, u_eff, v_eff, 0.0), 0.0
    e2 = v_perp / vp_norm

    if barrier_fn is None:
        h1, h2 = float(np.dot(hf, e1)), float(np.dot(hf, e2))
        a1, a2 = float(np.dot(anc, e1)), float(np.dot(anc, e2))
        aa, bb = h1 * a1 + h2 * a2, h1 * a2 - h2 * a1
        theta = max(-t_max, min(t_max, math.atan2(bb, aa))) if math.hypot(aa, bb) > 1e-12 else t_max
        return apply_rotor_steering(hf, u_eff, v_eff, theta), theta

    base_score = float(barrier_fn(hf))
    best_ang, best_score = 0.0, base_score
    best_res = apply_rotor_steering(hf, u_eff, v_eff, 0.0)
    for frac in (-1.0, -0.75, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 0.75, 1.0):
        ang = frac * t_max
        cand = apply_rotor_steering(hf, u_eff, v_eff, ang)
        sc = float(barrier_fn(cand.steered))
        tie_smaller = abs(sc - best_score) <= 1e-12 and abs(ang) < abs(best_ang) and sc > base_score
        if sc > best_score + 1e-12 or tie_smaller:
            best_score, best_ang, best_res = sc, ang, cand

    step = 0.25 * t_max
    lo, hi = max(-t_max, best_ang - step), min(t_max, best_ang + step)
    for _ in range(8):
        m1, m2 = lo + 0.381966 * (hi - lo), hi - 0.381966 * (hi - lo)
        r1, r2 = apply_rotor_steering(hf, u_eff, v_eff, m1), apply_rotor_steering(hf, u_eff, v_eff, m2)
        s1, s2 = float(barrier_fn(r1.steered)), float(barrier_fn(r2.steered))
        if s1 >= s2:
            hi = m2
            if s1 > best_score:
                best_score, best_ang, best_res = s1, m1, r1
        else:
            lo = m1
            if s2 > best_score:
                best_score, best_ang, best_res = s2, m2, r2
    if best_ang == 0.0 and best_score <= base_score + 1e-12:
        c_pos = apply_rotor_steering(hf, u_eff, v_eff, t_max)
        c_neg = apply_rotor_steering(hf, u_eff, v_eff, -t_max)
        s_pos, s_neg = float(barrier_fn(c_pos.steered)), float(barrier_fn(c_neg.steered))
        cand, ang, sc = (c_pos, t_max, s_pos) if s_pos >= s_neg else (c_neg, -t_max, s_neg)
        if sc >= base_score:
            return cand, ang
    return best_res, best_ang
