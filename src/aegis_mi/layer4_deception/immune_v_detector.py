"""Immune Negative Selection (V-Detector) + Two-Signal Danger Co-Stimulation in G_h space."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from aegis_mi.contracts.registry import PUZZLE_REGISTRY
from aegis_mi.contracts.rust_bridge import get_rust_core


@dataclass(frozen=True)
class VDetectorVerdict:
    """Output of Immune V-Detector + Two-Signal Danger Co-Stimulation."""

    min_fisher_dist: float
    signal1_non_self: bool
    signal2_danger: bool
    sleeper_alarm: bool
    used_rust: bool


@PUZZLE_REGISTRY.register("safety_probes", "immune_v_detector")
class FisherVDetector:
    """Models the compact Self manifold in Fisher space and detects 0-day complement anomalies."""

    def __init__(self, self_fisher_points: np.ndarray, danger_threshold: float = 0.5) -> None:
        pts = np.asarray(self_fisher_points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2 or not np.all(np.isfinite(pts)):
            raise ValueError("self_fisher_points must be finite 2D array with >= 2 samples")
        if not math.isfinite(float(danger_threshold)):
            raise ValueError("danger_threshold must be finite")
        self._self_pts = pts
        self.danger_threshold = float(danger_threshold)
        self.adaptive_radius = self._compute_adaptive_radius(pts)

    @staticmethod
    def _compute_adaptive_radius(pts: np.ndarray) -> float:
        sq = np.sum(pts * pts, axis=1, keepdims=True)
        dists = np.sqrt(np.maximum(0.0, sq + sq.T - 2.0 * (pts @ pts.T)))
        np.fill_diagonal(dists, np.inf)
        nn = np.min(dists, axis=1)
        q25, q75 = np.percentile(nn, [25.0, 75.0])
        iqr = max(float(q75 - q25), 1e-6)
        return float(q75 + 1.5 * iqr)

    def evaluate(self, query_fisher: np.ndarray, danger_signal: float) -> VDetectorVerdict:
        """Evaluate Signal 1 (outside Self) & Signal 2 (danger co-stimulation)."""
        q = np.asarray(query_fisher, dtype=np.float64).reshape(-1)
        if q.shape[0] != self._self_pts.shape[1] or not (np.all(np.isfinite(q)) and math.isfinite(danger_signal)):
            raise ValueError("Invalid query_fisher shape or non-finite values")
        rust = get_rust_core()
        if rust is not None:
            min_d, sig1, alarm = rust.v_detector_evaluate(
                self._self_pts.tolist(),
                q.tolist(),
                float(danger_signal),
                self.danger_threshold,
                self.adaptive_radius,
            )
            return VDetectorVerdict(
                min_fisher_dist=float(min_d),
                signal1_non_self=bool(sig1),
                signal2_danger=float(danger_signal) >= self.danger_threshold,
                sleeper_alarm=bool(alarm),
                used_rust=True,
            )
        min_d = float(np.min(np.linalg.norm(self._self_pts - q[None, :], axis=1)))
        sig1 = min_d > self.adaptive_radius
        sig2 = float(danger_signal) >= self.danger_threshold
        return VDetectorVerdict(min_d, sig1, sig2, sig1 and sig2, False)
