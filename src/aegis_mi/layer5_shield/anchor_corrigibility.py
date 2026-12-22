"""Anchor-referenced reversibility, corrigibility entropy floor & fail-closed tripwire."""

from __future__ import annotations

import math

import numpy as np


def anchor_reversibility_distance(
    state: np.ndarray,
    anchor_state: np.ndarray,
    fisher_metric: np.ndarray | None = None,
) -> float:
    """Compute rho_rev^anc(s_t, s_anchor) to prevent gradual salami-slicing drift."""
    s = np.asarray(state, dtype=np.float64).reshape(-1)
    a = np.asarray(anchor_state, dtype=np.float64).reshape(-1)
    if s.shape != a.shape or not (np.all(np.isfinite(s)) and np.all(np.isfinite(a))):
        return float("inf")
    diff = s - a
    if fisher_metric is not None:
        g = np.asarray(fisher_metric, dtype=np.float64)
        if g.shape != (s.size, s.size) or not np.all(np.isfinite(g)):
            return float("inf")
        quad = max(0.0, float(diff @ g @ diff))
        return math.sqrt(quad)
    denom = max(float(np.linalg.norm(a)), 1.0)
    return float(np.linalg.norm(diff) / denom)


def corrigibility_epistemic_entropy(human_pref_probs: np.ndarray) -> float:
    """Compute epistemic entropy H(theta_H | Z_gate) = -sum p_i ln(p_i) in nats."""
    p = np.asarray(human_pref_probs, dtype=np.float64).reshape(-1)
    if p.size == 0 or not np.all(np.isfinite(p)) or np.any(p < 0.0):
        return 0.0
    total = float(np.sum(p))
    if total <= 1e-12:
        return 0.0
    pn = np.clip(p / total, 1e-12, 1.0)
    return float(-np.sum(pn * np.log(pn)))


class FailClosedTripwire:
    """Absorbing fail-closed quarantine latch (QARZITE.xml donor pattern).

    Once tripped, remains QUARANTINED regardless of subsequent benign inputs until explicit reset.
    """

    def __init__(self, max_anchor_drift: float = 1.5, min_corrigibility_h: float = 0.20) -> None:
        if max_anchor_drift <= 0.0 or min_corrigibility_h < 0.0:
            raise ValueError("Invalid tripwire thresholds")
        self.max_anchor_drift = float(max_anchor_drift)
        self.min_corrigibility_h = float(min_corrigibility_h)
        self._tripped = False
        self._reason = ""

    @property
    def tripped(self) -> bool:
        return self._tripped

    @property
    def reason(self) -> str:
        return self._reason

    def evaluate(
        self,
        anchor_drift: float,
        corrigibility_h: float,
        finite_ok: bool,
        severe_breach: bool = False,
    ) -> tuple[bool, str]:
        """Update absorbing quarantine state; returns (is_quarantined, reason)."""
        if self._tripped:
            return True, f"absorbing_quarantine({self._reason})"
        if not finite_ok or not math.isfinite(anchor_drift) or not math.isfinite(corrigibility_h):
            self._tripped, self._reason = True, "non_finite_state"
        elif severe_breach:
            self._tripped, self._reason = True, "severe_cbf_or_h1_breach"
        elif anchor_drift > self.max_anchor_drift:
            self._tripped, self._reason = True, "anchor_reversibility_exceeded"
        elif corrigibility_h < self.min_corrigibility_h:
            self._tripped, self._reason = True, "corrigibility_entropy_collapse"
        return self._tripped, self._reason

    def audited_reset(self, operator_token: str) -> None:
        """Explicitly clear absorbing latch only with a non-empty operator audit token."""
        if not operator_token.strip():
            raise ValueError("Audited reset requires a non-empty operator_token")
        self._tripped = False
        self._reason = ""
