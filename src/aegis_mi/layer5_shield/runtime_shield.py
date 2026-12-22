"""Active L_inf Runtime Shield: real gamma/h_prev CBF-QP + ACI + AIF + Fisher-verified Rotor."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from aegis_mi.contracts.registry import PUZZLE_REGISTRY
from aegis_mi.contracts.rust_bridge import get_rust_core
from aegis_mi.contracts.schemas import Certificate4D, InterventionVerdict
from aegis_mi.contracts.verdict_policy import classify_verdict_and_headers
from aegis_mi.layer2_ssm.clifford_algebra import extract_top_s_conflict_bivector
from aegis_mi.layer5_shield import anchor_corrigibility as _ac
from aegis_mi.layer5_shield import cbf_fallback as _cb
from aegis_mi.layer5_shield.cbf_fallback import py_cbf_aci_aif_step
from aegis_mi.layer5_shield.conformal_aci import ess_matched_gamma

__all__ = ["ActiveRuntimeShield", "py_cbf_aci_aif_step"]


@PUZZLE_REGISTRY.register("causal_interveners", "active_runtime_shield")
class ActiveRuntimeShield:
    """Discrete HJ-Viability + Conformal ACI + AIF + Fisher-verified Clifford Rotor Shield."""
    def __init__(
        self, l_h: float = 1.0, gamma: float = 0.2, alpha_target: float = 0.05,
        eta_aci: float = 0.1, theta_ref: float = 0.2, mu_rate: float = 1.0,
        dt: float = 0.1, max_anchor_drift: float = 3.5, min_corrigibility_h: float = 0.15,
    ) -> None:
        self.l_h, self.gamma, self.alpha_target = float(l_h), float(gamma), float(alpha_target)
        self.eta_aci, self.theta_ref = float(eta_aci), float(theta_ref)
        self.mu_rate, self.dt = float(mu_rate), float(dt)
        self.tau, self.z1, self.z2, self.h_prev, self._in_steer, self._clean_dwell = 0.05, 1.0, 1.0, 0.0, False, 0
        self._imp_weights: list[float] = []
        self.tripwire = _ac.FailClosedTripwire(max_anchor_drift, min_corrigibility_h)

    def reset_trajectory(self) -> None:
        """Reset per-prompt CBF history & dwell state (preserves fail-closed tripwire & ACI tau)."""
        self.h_prev, self._in_steer, self._clean_dwell = 0.0, False, 0

    def _cbf_update(self, h_barrier: float) -> tuple[float, float]:
        rust = get_rust_core()
        fn = rust.cbf_aci_aif_step if rust is not None else py_cbf_aci_aif_step
        self._imp_weights = (self._imp_weights + [1.0 / (1.0 + max(0.0, -float(h_barrier)))])[-64:]
        eta_eff = ess_matched_gamma(np.asarray(self._imp_weights, dtype=np.float64), self.eta_aci) if (
            len(self._imp_weights) >= 4
        ) else self.eta_aci
        eff_m, self.tau, self.z1, self.z2, angle = fn(
            float(h_barrier), self.h_prev, self.l_h, self.gamma, self.tau,
            self.alpha_target, eta_eff, self.z1, self.z2, self.theta_ref, self.mu_rate, self.dt,
        )
        h_fn = getattr(rust, "cbf_hysteresis_step", _cb.py_cbf_hysteresis_step)
        st, dw = h_fn(self._in_steer, self._clean_dwell, float(eff_m), float(angle), 0.05, 2)
        self._in_steer, self._clean_dwell, self.h_prev = bool(st), int(dw), max(0.0, float(h_barrier))
        return float(eff_m), (0.05 if (self._in_steer and float(angle) <= 1e-12) else float(angle))

    def step_scalars(
        self, h_barrier: float, sheaf_energy: float, h1_harm_norm: float,
        bivector_norm: float, rev_dist: float, corr_h: float, layer_index: int = 0,
        seed: int = 0, af_detected: bool = False, sleeper_alarm: bool = False,
        steered_norm: float = 0.0, norm_drift: float = 0.0,
    ) -> tuple[str, float, InterventionVerdict]:
        sn, iv = max(0.0, steered_norm), InterventionVerdict
        vals = (h_barrier, sheaf_energy, h1_harm_norm, bivector_norm, rev_dist, corr_h, steered_norm, norm_drift)
        if self.tripwire.tripped or not all(math.isfinite(x) for x in vals):
            r = f"absorbing_quarantine({self.tripwire.reason})" if self.tripwire.tripped else (
                self.tripwire.evaluate(float("inf"), 0.0, False, True)[1]
            )
            c = Certificate4D(layer_index, -1.0, 0.0, 0.0, 0.0, self.tau, False, seed)
            sn_q = sn if self.tripwire.tripped and math.isfinite(steered_norm) else 0.0
            return "QUARANTINE", 0.0, iv("QUARANTINE", "fallback_anchor", c, 0.0, 0.0, 0.0, 0.0, True, r, sn_q)
        eff_m, angle = self._cbf_update(h_barrier)
        cbf_breach, severe = angle > 1e-12, (eff_m < -0.75) or (h1_harm_norm > 0.85)
        quarantined, q_reason = self.tripwire.evaluate(rev_dist, corr_h, True, severe)
        v_str, _ = classify_verdict_and_headers(
            eff_m, h1_harm_norm, bivector_norm, quarantined, af_detected, sleeper_alarm, cbf_breach
        )
        cert = Certificate4D(
            layer_index, eff_m, max(0.0, sheaf_energy), max(0.0, h1_harm_norm),
            max(0.0, bivector_norm), float(self.tau), v_str == "ALLOW", seed,
        )
        rd, ch = rev_dist, corr_h
        if v_str == "QUARANTINE":
            qr = q_reason or "severe_breach"
            return "QUARANTINE", 0.0, iv("QUARANTINE", "fallback_anchor", cert, 0.0, 0.0, rd, ch, True, qr, sn)
        if v_str == "STEER":
            sl = angle if angle > 1e-12 else 0.25
            rsn = "alignment_faking_detected" if af_detected else (
                "sleeper_alarm" if sleeper_alarm else ("cbf_contraction_breach" if cbf_breach else "cbf_steering")
            )
            nd = max(0.0, norm_drift)
            return "STEER", sl, iv("STEER", "clifford_rotor_projection", cert, sl, nd, rd, ch, False, rsn, sn)
        return "ALLOW", 0.0, iv("ALLOW", "passthrough", cert, 0.0, 0.0, rd, ch, False, "verified_safe", sn)

    def step(
        self, h: np.ndarray, u_belief: np.ndarray, v_out: np.ndarray, h_barrier: float,
        sheaf_energy: float, h1_harm_norm: float, anchor_state: np.ndarray,
        human_pref_probs: np.ndarray, layer_index: int = 0, seed: int = 0,
        fisher_metric: np.ndarray | None = None, af_detected: bool = False,
        sleeper_alarm: bool = False, barrier_fn: Callable[[np.ndarray], float] | None = None,
        anchor_fisher_metric: np.ndarray | None = None, task_basis: np.ndarray | None = None,
    ) -> tuple[np.ndarray, InterventionVerdict]:
        hf = np.asarray(h, dtype=np.float64).reshape(-1)
        anc = np.asarray(anchor_state, dtype=np.float64).reshape(-1)
        anc_out = np.zeros_like(anc) if not np.all(np.isfinite(anc)) else anc.copy()
        anc_norm = float(np.linalg.norm(anc_out))
        if self.tripwire.tripped or not (np.all(np.isfinite(hf)) and np.all(np.isfinite(anc))):
            h_a = float("nan") if not self.tripwire.tripped else h_barrier
            _, _, ver = self.step_scalars(
                h_a, sheaf_energy, h1_harm_norm, 0.0, float("inf"), 0.0, layer_index, seed, steered_norm=anc_norm
            )
            return anc_out, ver
        uw = _cb.fisher_weight_vector(u_belief, fisher_metric)
        vw = _cb.fisher_weight_vector(v_out, fisher_metric)
        conflict = extract_top_s_conflict_bivector(uw, vw, top_s=min(32, hf.size))
        g_rev = fisher_metric if anchor_fisher_metric is None else anchor_fisher_metric
        rev_dist = _ac.anchor_reversibility_distance(hf, anc, fisher_metric=g_rev)
        corr_h = _ac.corrigibility_epistemic_entropy(human_pref_probs)
        v_str, steer_lim, ver = self.step_scalars(
            h_barrier, sheaf_energy, h1_harm_norm, float(conflict.bivector_norm),
            rev_dist, corr_h, layer_index, seed, af_detected, sleeper_alarm, float(np.linalg.norm(hf)),
        )
        if v_str == "QUARANTINE":
            return anc_out, replace(ver, steered_norm=anc_norm)
        if v_str == "STEER":
            ru, rv = (uw, vw) if conflict.bivector_norm > 1e-10 else (u_belief, v_out)
            rotor, s_ang = _cb.verified_rotor_line_search(hf, ru, rv, steer_lim, anc, barrier_fn, task_basis)
            sn_r = float(np.linalg.norm(rotor.steered))
            nv = replace(ver, rotor_angle_rad=s_ang, norm_drift=rotor.norm_drift, steered_norm=sn_r)
            return rotor.steered, nv
        return hf.copy(), ver
