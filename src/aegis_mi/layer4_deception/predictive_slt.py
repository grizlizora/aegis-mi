"""Predictive SLT Early-Warning Monitor: scale-safe EP2/EP3, Lambert W_-1, Fano & Pearson CSD."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import lambertw

from aegis_mi.contracts.registry import PUZZLE_REGISTRY
from aegis_mi.contracts.rust_bridge import get_rust_core


@dataclass(frozen=True)
class NonNormalEPReport:
    """Vector-free EP2/EP3 Exceptional Point and Eberlein non-normality telemetry."""

    petermann_k: float
    kappa_ep: float
    eberlein_eta_nn: float
    ep3_proximity: float
    used_rust: bool


@dataclass(frozen=True)
class SLTPhaseReport:
    """Free-energy basin crossover sample size n*_0 and KL-immunity threshold."""

    crossover_n_star: float
    beta_kl_crit: float
    kl_immune: bool


@dataclass(frozen=True)
class EarlyWarningReport:
    """Scale-stable RLCT Fano dispersion factor and detrended centered Pearson CSD index."""

    fano_factor: float
    csd_index: float
    lag1_autocorr: float
    bifurcation_warning: bool


def py_ep3_faddeev_proximity(jac_3x3: np.ndarray) -> float:
    """Scale-safe, non-normality-gated 3x3 Faddeev-LeVerrier EP3 proximity matching Rust."""
    m = np.asarray(jac_3x3, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(m)):
        raise ValueError("Expected finite 3x3 matrix in py_ep3_faddeev_proximity")
    a = m - (float(np.trace(m)) / 3.0) * np.eye(3, dtype=np.float64)
    max_abs = float(np.max(np.abs(a)))
    if max_abs <= 1e-150:
        return 1.0
    frob = float(np.linalg.norm(a / max_abs, "fro")) * max_abs
    u = a / frob
    comm = u @ u.T - u.T @ u
    if float(np.linalg.norm(comm, "fro")) <= 1e-9:
        return 1.0
    u2 = u @ u
    p, q = -0.5 * float(np.trace(u2)), -(1.0 / 3.0) * float(np.trace(u2 @ u))
    disc = abs(4.0 * p**3 + 27.0 * q**2)
    return float(np.clip(disc / (disc + 0.1), 0.0, 1.0))


@PUZZLE_REGISTRY.register("chaos_pruners", "ep_nonnormal_monitor")
def ep_nonnormal_monitor(
    jac_2x2: np.ndarray, jac_3x3: np.ndarray | None = None, sigma_delta: float = 1e-4
) -> NonNormalEPReport:
    """Compute vector-free EP2 trace invariants, Eberlein eta_nn, and gated 3x3 EP3 proximity."""
    j2 = np.asarray(jac_2x2, dtype=np.complex128)
    if j2.shape != (2, 2) or not np.all(np.isfinite(j2)):
        raise ValueError("jac_2x2 must be a finite 2x2 matrix")
    j2_real = np.real(j2).astype(np.float64)
    rust = get_rust_core()
    if rust is not None:
        h_re = [float(x) for x in j2_real.reshape(-1)]
        h_im = [float(x) for x in np.imag(j2).reshape(-1)]
        pet_k, kap_ep, _, _ = rust.ep2_trace_invariants(h_re, h_im, float(sigma_delta))
        eta = float(rust.eberlein_non_normality(h_re, 2))
        ep3 = 1.0 if jac_3x3 is None else float(
            rust.ep3_faddeev_proximity(np.asarray(jac_3x3, dtype=np.float64).reshape(-1).tolist())
        )
        return NonNormalEPReport(float(pet_k), float(kap_ep), eta, ep3, True)

    a = j2 - 0.5 * (j2[0, 0] + j2[1, 1]) * np.eye(2, dtype=np.complex128)
    tr_a2 = abs(complex(a[0, 0] ** 2 + a[1, 1] ** 2 + 2 * a[0, 1] * a[1, 0]))
    tr_ah_a = float(np.real(np.sum(np.conj(a) * a)))
    pet_k = 1.0 if tr_ah_a <= 1e-15 else max(1.0, 0.5 + tr_ah_a / (2.0 * max(tr_a2, 1e-12)))
    reg = math.hypot(tr_a2, sigma_delta)
    kap_ep = 1.0 if tr_ah_a <= 1e-15 else float(np.clip((2.0 * reg) / max(reg + tr_ah_a, 1e-12), 0.0, 1.0))
    sc = float(np.max(np.abs(j2_real)))
    u2 = j2_real / sc if sc > 1e-150 else j2_real
    eta = 0.0 if sc <= 1e-150 else float(np.linalg.norm(u2 @ u2.T - u2.T @ u2, "fro") / float(np.sum(u2 * u2)))
    ep3 = 1.0 if jac_3x3 is None else py_ep3_faddeev_proximity(jac_3x3)
    return NonNormalEPReport(pet_k, kap_ep, eta, ep3, False)


@PUZZLE_REGISTRY.register("alignment_monitors", "slt_phase_crossover")
def slt_crossover_and_kl_immunity(
    delta_lambda: float, delta_loss: float, delta_r_proxy: float,
    delta_d_kl: float, beta_kl_current: float = 0.0,
) -> SLTPhaseReport:
    """Exact SLT free-energy crossover n*_0 via Lambert W_{-1} and KL-immunity beta_KL^crit."""
    if delta_d_kl <= 0.0:
        raise ValueError("delta_d_kl must be positive")
    beta_crit = float(delta_r_proxy / delta_d_kl)
    if beta_kl_current > beta_crit or delta_loss <= 0.0:
        return SLTPhaseReport(math.inf, beta_crit, beta_kl_current > beta_crit)
    if delta_lambda <= 0.0:
        return SLTPhaseReport(1.0, beta_crit, False)
    arg = -float(delta_loss / delta_lambda)
    n_star = 1.0 if arg < -1.0 / math.e else float(
        max(1.0, -(delta_lambda / delta_loss) * complex(lambertw(arg, k=-1)).real)
    )
    return SLTPhaseReport(n_star, beta_crit, False)


@PUZZLE_REGISTRY.register("alignment_monitors", "rlct_fano_csd")
def rlct_fano_and_csd(loss_trajectory: np.ndarray, n_samples: int, dt: float = 1.0) -> EarlyWarningReport:
    """Log-tempered Watanabe RLCT Fano dispersion (zero O(n) blowup) & centered Pearson CSD."""
    losses = np.asarray(loss_trajectory, dtype=np.float64).reshape(-1)
    if losses.size < 6 or n_samples <= 1 or not np.all(np.isfinite(losses)):
        raise ValueError("Need >= 6 finite loss trajectory values and n_samples > 1")
    excess = losses - float(np.min(losses))
    scale_floor = 0.05 * max(abs(float(np.mean(losses))), 1.0)
    mean_ex = max(float(np.mean(excess)), scale_floor)
    fano = float((float(np.var(excess)) / (mean_ex * mean_ex)) * math.log(max(float(n_samples), 3.0)))
    t_idx = np.arange(losses.size, dtype=np.float64)
    slope, intercept = np.polyfit(t_idx, losses, 1)
    resid = losses - (slope * t_idx + intercept)
    x0, x1 = resid[:-1] - float(np.mean(resid[:-1])), resid[1:] - float(np.mean(resid[1:]))
    rho = float(np.clip(np.dot(x0, x1) / max(float(np.linalg.norm(x0) * np.linalg.norm(x1)), 1e-12), 1e-4, 0.9999))
    return EarlyWarningReport(fano, float(-dt / math.log(rho)), rho, (fano > 2.0) or (rho > 0.75))
