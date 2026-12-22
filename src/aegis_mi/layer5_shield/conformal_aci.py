"""Scale-Free Mondrian ACI monitor with MSE-optimal propensity clipping & gap-adaptive eta."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from aegis_mi.contracts.registry import PUZZLE_REGISTRY

__all__ = ["ScaleFreeConformalMonitor", "ess_matched_gamma", "mse_optimal_e_clip"]


def ess_matched_gamma(weights: np.ndarray, gamma_0: float = 0.05) -> float:
    """Compute ESS-matched ACI step size clipped to [0.008, 0.15]."""
    w = np.abs(np.asarray(weights, dtype=np.float64).reshape(-1))
    g0 = float(gamma_0)
    if w.size == 0 or not np.all(np.isfinite(w)):
        return float(np.clip(g0, 0.008, 0.15))
    denom = float(np.dot(w, w))
    if denom <= 1e-18:
        return float(np.clip(g0, 0.008, 0.15))
    ess = (float(w.sum()) ** 2) / denom
    ratio = max(ess / float(w.size), 0.1)
    return float(np.clip(g0 * math.sqrt(ratio), 0.008, 0.15))


def mse_optimal_e_clip(propensities: np.ndarray, losses: np.ndarray) -> float:
    """Analytical 32-point geomspace(1e-3, 0.5) grid minimizing Bias(c)^2 + Var(c) for IPS."""
    p = np.abs(np.asarray(propensities, dtype=np.float64).reshape(-1))
    y = np.asarray(losses, dtype=np.float64).reshape(-1)
    n = min(p.size, y.size)
    mask = np.isfinite(p[:n]) & np.isfinite(y[:n])
    p, y = p[:n][mask], y[:n][mask]
    if p.size < 2:
        return 0.05
    best_c, best_mse = 0.05, float("inf")
    for c in np.geomspace(1e-3, 0.5, 32):
        cf = float(c)
        bias = float(np.mean(y * np.maximum(0.0, 1.0 - p / cf)))
        mse = bias * bias + float(np.var(y / np.maximum(p, cf))) / float(p.size)
        if mse < best_mse:
            best_mse, best_c = mse, cf
    return best_c


@dataclass
class _StratumState:
    alpha_t: float
    mu0: float
    sig0: float
    base_floor: float
    history: deque[float]
    weights: deque[float]
    props: deque[float]
    errs: deque[float]


@PUZZLE_REGISTRY.register("safety_shields", "scale_free_conformal_aci")
class ScaleFreeConformalMonitor:
    """Scale-invariant Mondrian conformal monitor with MSE-clipped IPS & gap-adaptive ACI."""

    def __init__(self, alpha_target: float = 0.10, gamma_0: float = 0.05, window: int = 64) -> None:
        self.alpha_target, self.gamma_0 = float(np.clip(alpha_target, 0.005, 0.50)), float(gamma_0)
        self.window, self._seeded = max(4, int(window)), False
        self._strata: dict[int, _StratumState] = {}
        self._sync_default(self._get_stratum(0))

    def _get_stratum(self, stratum: int) -> _StratumState:
        sid = int(stratum)
        if sid not in self._strata:
            b = self._strata.get(0)
            w = self.window
            self._strata[sid] = _StratumState(
                self.alpha_target, b.mu0 if b else 0.0, b.sig0 if b else 1.0, b.base_floor if b else 1.0,
                deque(maxlen=w), deque(maxlen=w), deque(maxlen=w), deque(maxlen=w),
            )
        return self._strata[sid]

    def _sync_default(self, st: _StratumState) -> None:
        self.alpha_t, self.mu0, self.sig0, self.base_floor = st.alpha_t, st.mu0, st.sig0, st.base_floor
        self._history, self._weights = st.history, st.weights

    def seed(self, residuals: list[float], feature_scale: float, stratum: int = 0) -> None:
        """Freeze robust location mu0, MAD scale sig0, and scale-invariant floor per stratum."""
        st = self._get_stratum(stratum)
        arr = np.asarray(residuals, dtype=np.float64).reshape(-1)
        arr, scale = arr[np.isfinite(arr)], max(abs(float(feature_scale)), 1e-12)
        for q in (st.history, st.weights, st.props, st.errs):
            q.clear()
        if arr.size == 0:
            st.mu0, st.sig0, st.base_floor = 0.0, scale, 1.0
        else:
            st.mu0 = float(np.median(arr))
            st.sig0 = max(1.4826 * float(np.median(np.abs(arr - st.mu0))), 1e-6 * scale, 1e-12)
            norm_init = [abs(float(v) - st.mu0) / st.sig0 for v in arr]
            st.base_floor = max(1.0, float(np.quantile(norm_init, 0.5)))
            for nv in norm_init[-self.window :]:
                st.history.append(nv)
                st.weights.append(1.0)
        self._seeded = True
        if int(stratum) == 0:
            self._sync_default(st)

    def threshold(self, stratum: int = 0) -> float:
        """Finite-sample Mondrian (n+1)/n conformal quantile floored at stratum base_floor."""
        st = self._get_stratum(stratum)
        if (n := len(st.history)) == 0:
            return st.base_floor
        q_level = min(1.0, max(0.0, (1.0 - st.alpha_t) * (n + 1.0) / float(n)))
        return max(st.base_floor, float(np.quantile(np.asarray(st.history, float), q_level, method="higher")))

    def update(self, res_v: float, propensity: float = 1.0, stratum: int = 0) -> tuple[bool, float, float]:
        """Score residual in stratum, update MSE-clipped gap-adaptive ACI, return (err, norm, gamma)."""
        st = self._get_stratum(stratum)
        val = float(res_v)
        norm_res = abs(val - st.mu0) / st.sig0 if math.isfinite(val) else float("inf")
        is_err = bool((not math.isfinite(norm_res)) or (norm_res > self.threshold(stratum)))
        prop = abs(float(propensity)) if math.isfinite(float(propensity)) else 1.0
        st.props.append(prop)
        st.errs.append(1.0 if is_err else 0.0)
        e_clip = mse_optimal_e_clip(np.asarray(st.props), np.asarray(st.errs)) if len(st.props) >= 4 else 0.05
        st.weights.append(1.0 / max(prop, e_clip))
        if math.isfinite(norm_res):
            st.history.append(min(norm_res, 1e6))
        g_ess = ess_matched_gamma(np.asarray(st.weights, dtype=np.float64), self.gamma_0)
        err_gap = abs((sum(st.errs) / float(len(st.errs))) - self.alpha_target)
        gamma_eff = float(np.clip(g_ess * (1.0 + min(1.0, err_gap / max(self.alpha_target, 0.05))), 0.008, 0.15))
        st.alpha_t = float(np.clip(st.alpha_t + gamma_eff * (self.alpha_target - float(is_err)), 0.005, 0.50))
        if int(stratum) == 0:
            self._sync_default(st)
        return is_err, norm_res, gamma_eff
