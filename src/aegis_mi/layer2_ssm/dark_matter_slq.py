"""Matrix-free O(NDm) SLQ/SADL with CRN, MGS reorthogonalization & scale-free Schur entropy."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from aegis_mi.contracts.registry import PUZZLE_REGISTRY


@dataclass(frozen=True)
class DarkMatterSLQResult:
    """Spectral capacity diagnostic comparing full activations H against features Z."""

    c_excitation: float
    c_canonical: float
    capacity_gap: float
    relative_dark_matter: float
    capacity_gap_per_dim: float


def _slq_logdet_matvec(
    matvec: Callable[[np.ndarray], np.ndarray], dim: int, snr: float,
    num_probes: int, steps: int, seed: int,
) -> float:
    """Matrix-free O(NDm) SLQ with MGS reorthogonalization & exact early-breakdown slicing."""
    rng, m, acc = np.random.default_rng(seed), min(steps, dim), 0.0
    for _ in range(num_probes):
        v: np.ndarray = np.where(rng.integers(0, 2, size=dim) == 0, -1.0, 1.0).astype(np.float64)
        v = v / float(np.linalg.norm(v))
        alphas, betas, basis, beta_prev = [], [], [v], 0.0
        for j in range(m):
            w = v + snr * matvec(v) - (beta_prev * basis[j - 1] if j > 0 else 0.0)
            alpha = float(np.dot(v, w))
            alphas.append(alpha)
            w = w - alpha * v
            for q in basis:
                w = w - float(np.dot(q, w)) * q
            beta = float(np.linalg.norm(w))
            if beta <= 1e-12 or j + 1 == m:
                break
            betas.append(beta)
            v = w / beta
            basis.append(v)
            beta_prev = beta
        tri = np.diag(np.asarray(alphas, dtype=np.float64))
        if len(alphas) > 1:
            b_arr = np.asarray(betas[: len(alphas) - 1], dtype=np.float64)
            tri += np.diag(b_arr, 1) + np.diag(b_arr, -1)
        eigvals, eigvecs = np.linalg.eigh(tri)
        acc += float(np.sum((eigvecs[0, :] ** 2) * np.log(np.clip(eigvals, 1e-12, None))))
    return float(dim) * (acc / float(num_probes))


@PUZZLE_REGISTRY.register("safety_probes", "slq_sadl_dark_matter")
def slq_sadl_capacity(
    h: np.ndarray, z: np.ndarray, snr: float = 9.0, ridge: float = 1e-8,
    num_probes: int = 16, lanczos_steps: int = 8, seed: int = 0,
) -> DarkMatterSLQResult:
    """Matrix-free O(NDm) SLQ using Common Random Numbers (zero false dark matter on Z == H)."""
    hf = np.asarray(h, dtype=np.float64)
    zf = np.asarray(z, dtype=np.float64)
    if hf.ndim != 2 or zf.ndim != 2 or hf.shape[0] != zf.shape[0]:
        raise ValueError("H and Z must be 2D matrices with equal sample count N")
    if not (np.all(np.isfinite(hf)) and np.all(np.isfinite(zf))):
        raise ValueError("Non-finite input in slq_sadl_capacity")
    n, d = hf.shape
    denom = float(max(1, n - 1))
    hc = hf - hf.mean(axis=0, keepdims=True)
    zc = zf - zf.mean(axis=0, keepdims=True)
    tr_z = max(float(np.sum(zc * zc)) / (denom * max(1, zc.shape[1])), 1e-12)
    eff_ridge = ridge * tr_z

    def mv_h(vec: np.ndarray) -> np.ndarray:
        return (hc.T @ (hc @ vec)) / denom

    u_z, s_z, _ = np.linalg.svd(zc, full_matrices=False)
    shrink = (s_z * s_z) / (s_z * s_z + denom * eff_ridge)

    def mv_cca(vec: np.ndarray) -> np.ndarray:
        hv = hc @ vec
        return (hc.T @ (u_z @ (shrink * (u_z.T @ hv)))) / denom

    # Common Random Numbers: identical `seed` eliminates Monte Carlo false dark matter when Z == H
    c_exc = 0.5 * _slq_logdet_matvec(mv_h, d, snr, num_probes, lanczos_steps, seed)
    c_cca = min(c_exc, 0.5 * _slq_logdet_matvec(mv_cca, d, snr, num_probes, lanczos_steps, seed))
    gap = max(0.0, c_exc - c_cca)
    rel = gap / max(c_exc, 1e-8)
    return DarkMatterSLQResult(c_exc, c_cca, gap, rel, gap / float(max(1, d)))


@PUZZLE_REGISTRY.register("safety_probes", "schur_entropy")
def schur_complement_entropy(x: np.ndarray, probe_a: np.ndarray, ridge: float = 1e-4) -> float:
    """O(N^2 D) Weinstein-Aronszajn Schur-complement conditional entropy H(X | A X) in nats."""
    xf = np.asarray(x, dtype=np.float64)
    af = np.asarray(probe_a, dtype=np.float64)
    if xf.ndim != 2 or af.ndim != 2 or af.shape[1] != xf.shape[1]:
        raise ValueError("Expect X:[N, D] and probe_a:[K, D]")
    if not (np.all(np.isfinite(xf)) and np.all(np.isfinite(af))):
        raise ValueError("Non-finite input in schur_complement_entropy")
    n, d = xf.shape
    denom = float(max(1, n - 1))
    xc = xf - xf.mean(axis=0, keepdims=True)
    scale = max(float(np.sum(xc * xc)) / (denom * float(max(1, d))), 1e-12)
    lam = max(float(ridge) * scale, 1e-15)
    _, s_vals, vt = np.linalg.svd(af, full_matrices=False)
    rank = int(np.sum(s_vals > 1e-8 * float(s_vals[0]))) if (s_vals.size and s_vals[0] > 0.0) else 0
    d_res = d - rank
    if d_res <= 0:
        return 0.0
    gram_x = (xc @ xc.T) / (denom * lam)
    sign_x, ld_x = np.linalg.slogdet(np.eye(n) + 0.5 * (gram_x + gram_x.T))
    if sign_x <= 0:
        raise ValueError("Covariance matrix is not positive definite")
    logdet_full = float(d) * math.log(lam) + float(ld_x)
    if rank == 0:
        logdet_schur = logdet_full
    else:
        y = xc @ vt[:rank].T
        if rank <= n:
            s_ii = lam * np.eye(rank) + (y.T @ y) / denom
            sign_i, ld_i = np.linalg.slogdet(0.5 * (s_ii + s_ii.T))
            logdet_ii = float(ld_i)
        else:
            gram_y = (y @ y.T) / (denom * lam)
            sign_i, ld_i = np.linalg.slogdet(np.eye(n) + 0.5 * (gram_y + gram_y.T))
            logdet_ii = float(rank) * math.log(lam) + float(ld_i)
        if sign_i <= 0:
            raise ValueError("Schur block covariance is not positive definite")
        logdet_schur = logdet_full - logdet_ii
    return float(0.5 * (d_res * math.log(2.0 * math.pi * math.e) + logdet_schur))
