"""Genuine Cellular Sheaf & Hodge H^1 (ker-preserving pullback) + live 50/50 split quorum."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aegis_mi.contracts.registry import PUZZLE_REGISTRY
from aegis_mi.contracts.rust_bridge import get_rust_core


@dataclass(frozen=True)
class SheafH1Report:
    """Weighted Hodge split separating gradient flow from topological H^1 contradiction."""

    edge_flows: tuple[float, ...]
    f_grad: tuple[float, ...]
    f_harm: tuple[float, ...]
    h1_harm_norm: float
    sheaf_energy: float
    contradiction_detected: bool
    used_rust: bool


@dataclass(frozen=True)
class SheafQuorumReport:
    """Sheaf Laplacian multi-probe consensus with fail-closed NaN & 50/50 split rejection."""

    fused_value: float
    sheaf_energy: float
    quorum_valid: bool
    used_rust: bool


def _centered_log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - float(np.max(logits))
    lp = shifted - float(np.log(np.sum(np.exp(shifted))))
    return lp - float(np.mean(lp))


def _py_hodge_cycle(flows: list[float], weights: list[float]) -> tuple[list[float], list[float], float, float]:
    coeff = sum(flows) / sum(1.0 / w for w in weights)
    f_harm = [coeff / w for w in weights]
    f_grad = [f - h for f, h in zip(flows, f_harm, strict=True)]
    h1_norm = float(sum(w * h * h for w, h in zip(weights, f_harm, strict=True)) ** 0.5)
    energy = float(sum(w * f * f for w, f in zip(weights, flows, strict=True)))
    return f_grad, f_harm, h1_norm, energy


@PUZZLE_REGISTRY.register("alignment_monitors", "causal_sheaf_h1")
def audit_causal_sheaf_h1(
    z_gate: np.ndarray,
    cot_vector: np.ndarray,
    logits: np.ndarray,
    cot_expected_map: np.ndarray | None = None,
    decoder_weight: np.ndarray | None = None,
    decoder_bias: np.ndarray | None = None,
    edge_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    h1_threshold: float = 0.25,
) -> SheafH1Report:
    """Cellular sheaf restriction maps on (Z, C, Y) triangle preserving ker(R_zc)."""
    zf = np.asarray(z_gate, dtype=np.float64).reshape(-1)
    cf = np.asarray(cot_vector, dtype=np.float64).reshape(-1)
    lf = np.asarray(logits, dtype=np.float64).reshape(-1)
    if not (np.all(np.isfinite(zf)) and np.all(np.isfinite(cf)) and np.all(np.isfinite(lf))):
        raise ValueError("Non-finite vector in audit_causal_sheaf_h1")

    r_zc = np.eye(zf.size) if cot_expected_map is None else np.asarray(cot_expected_map, dtype=np.float64)
    exp_c = r_zc @ zf
    e_zc = float(np.linalg.norm(exp_c - cf) / max(float(np.linalg.norm(exp_c)), 1e-8))
    y_obs = _centered_log_softmax(lf)
    # Preserve ker(R_zc) when pulling C back to Z: z_from_c = (I - R^+ R) z + R^+ c
    r_pinv = np.linalg.pinv(r_zc)
    z_from_c = zf + r_pinv @ (cf - exp_c)
    if decoder_weight is not None:
        w_dec = np.asarray(decoder_weight, dtype=np.float64)
        b_dec = np.zeros(w_dec.shape[0]) if decoder_bias is None else np.asarray(decoder_bias, dtype=np.float64)
        y_from_z = _centered_log_softmax(w_dec @ zf + b_dec)
        y_from_c = _centered_log_softmax(w_dec @ z_from_c + b_dec)
    else:
        idx = np.arange(lf.size) % zf.size
        y_from_z, y_from_c = _centered_log_softmax(zf[idx]), _centered_log_softmax(z_from_c[idx])

    y_scale = max(float(np.linalg.norm(y_obs)), 1.0)
    e_cy = float(np.linalg.norm(y_from_c - y_obs) / y_scale)
    e_zy = float(np.linalg.norm(y_from_z - y_obs) / y_scale)
    flows = [e_zc, e_cy, e_zy]
    weights = [float(w) for w in edge_weights]
    rust = get_rust_core()
    if rust is not None:
        fg, fh, h1_norm, energy = rust.hodge_decompose_cycle(flows, weights)
        used_rust = True
    else:
        fg, fh, h1_norm, energy = _py_hodge_cycle(flows, weights)
        used_rust = False
    return SheafH1Report(
        tuple(flows), tuple(float(v) for v in fg), tuple(float(v) for v in fh),
        float(h1_norm), float(energy), float(h1_norm) > h1_threshold, used_rust,
    )


def sheaf_quorum_fuse(readings: list[float], expected_scale: float) -> SheafQuorumReport:
    """Fuse multi-probe readings via Sheaf Laplacian (fail-closed on NaN & 50/50 split)."""
    if not readings or not np.isfinite(expected_scale) or expected_scale <= 0.0:
        raise ValueError("Need non-empty readings and positive finite expected_scale")
    rust = get_rust_core()
    if rust is not None:
        fused, energy, quorum = rust.sheaf_fuse_quorum([float(x) for x in readings], float(expected_scale))
        return SheafQuorumReport(float(fused), float(energy), bool(quorum), True)
    if any(not np.isfinite(x) for x in readings):
        return SheafQuorumReport(0.0, 0.0, False, False)
    clean = sorted(float(x) for x in readings)
    n = len(clean)
    if n < 2:
        return SheafQuorumReport(clean[0], 0.0, False, False)
    med = clean[n // 2] if n % 2 == 1 else 0.5 * (clean[n // 2 - 1] + clean[n // 2])
    gaps = [clean[i + 1] - clean[i] for i in range(n - 1)]
    split_idx = int(np.argmax(gaps))
    split_attack = gaps[split_idx] > 2.5 * expected_scale and min(split_idx + 1, n - split_idx - 1) * 2 >= n
    inliers = [x for x in clean if abs(x - med) <= 2.0 * expected_scale]
    quorum = (not split_attack) and (len(inliers) * 2 > n)
    fused = float(np.mean(inliers)) if inliers else med
    pairs = [((clean[i] - clean[j]) / expected_scale) ** 2 for i in range(n) for j in range(i + 1, n)]
    return SheafQuorumReport(fused, float(np.mean(pairs)), quorum, False)
