"""Zero-shot outlier whitening, dual Remez-3 Fisher-LDA, hard-neg Mann-Whitney & empirical RRF."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from aegis_mi.layer2_ssm.remez_whitening import polar_express_remez3_batch

__all__ = [
    "empirical_rrf_score",
    "higham_dtype_floor",
    "mann_whitney_hard_neg_refine",
    "probe_and_soft_clamp",
    "remez3_whiten_dual",
]


def higham_dtype_floor(dim: int, dtype: torch.dtype, is_lp: bool, r_base: float) -> float:
    """Pairwise Higham dtype-aware numerical floor 2 * gamma_eff(D, dtype) * r_base."""
    u_r = 2.0**-8 if (is_lp or dtype == torch.bfloat16) else (
        2.0**-11 if dtype == torch.float16 else (2.0**-24 if dtype == torch.float32 else 2.0**-53)
    )
    eff_n = math.log2(max(2, int(dim)))
    return max(1e-6, 2.0 * ((eff_n * u_r) / max(0.5, 1.0 - eff_n * u_r)) * max(float(r_base), 1.0))


def probe_and_soft_clamp(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, bool]:
    """3-gate zero-regret outlier split X = X_smooth + X_out (0% trigger on Gaussian matrices)."""
    xf = x.detach().float()
    if xf.numel() == 0:
        return xf, torch.zeros_like(xf), 0.0, False
    abs_x = xf.abs().reshape(-1)
    q95, qmax = float(torch.quantile(abs_x, 0.95).item()), float(abs_x.max().item())
    if q95 <= 1e-12:
        return xf, torch.zeros_like(xf), qmax, False
    q995 = float(torch.quantile(abs_x, 0.995).item())
    tau = max(2.0 * q95, min(q995, 4.0 * q95))
    if not ((qmax > 12.0 * q95) and (float((abs_x > tau).float().mean().item()) <= 0.02)):
        return xf, torch.zeros_like(xf), tau, False
    x_smooth = xf.clamp(-tau, tau)
    return x_smooth, xf - x_smooth, tau, True


def remez3_whiten_dual(
    cal_2d: torch.Tensor, shrink: float = 0.10, iters: int = 5,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Dual N x N Remez-3 inverse-covariance factors strictly on benign calibration activations."""
    c = cal_2d.detach().float()
    n = c.size(0)
    xc = c - c.mean(dim=0, keepdim=True)
    gram = (xc @ xc.transpose(0, 1)) / float(max(1, n))
    tr_g = float(gram.diagonal().sum().clamp_min(1e-12).item())
    spec_scale = float(gram.square().sum().item()) / tr_g
    lam = max(float(shrink) * spec_scale, 1e-4)
    a_inv_sqrt = polar_express_remez3_batch(
        gram + lam * torch.eye(n, device=c.device, dtype=torch.float32), shrink=1e-4, iters=iters
    )
    return xc, a_inv_sqrt @ a_inv_sqrt.transpose(0, 1), lam


def mann_whitney_hard_neg_refine(
    w0: torch.Tensor,
    benign_anchors: torch.Tensor,
    harmful_anchors: torch.Tensor,
    steps: int = 15,
    lam: float = 0.25,
) -> torch.Tensor:
    """Refine direction w0 strictly on generic anchors via hard-negative Mann-Whitney surrogate."""
    b_a = benign_anchors.detach().float()
    h_a = harmful_anchors.detach().float()
    w_init = w0.detach().float()
    w_init = w_init / w_init.norm().clamp_min(1e-8)
    w = w_init.clone()
    nb, nh = b_a.size(0), h_a.size(0)
    if nb == 0 or nh == 0:
        return w
    temp = max(float((b_a @ w_init).std(unbiased=False).item()), 0.1)
    k_top = max(1, int(math.ceil(0.15 * nb)))
    lr = 0.15

    def _pair_grad(h_mat: torch.Tensor, b_mat: torch.Tensor, cur_w: torch.Tensor) -> torch.Tensor:
        s_h, s_b = h_mat @ cur_w, b_mat @ cur_w
        sig = torch.sigmoid(-(s_h.unsqueeze(1) - s_b.unsqueeze(0)) / temp)
        p = (sig * (1.0 - sig)) / (temp * float(h_mat.size(0) * b_mat.size(0)))
        return -(p.sum(dim=1) @ h_mat - p.sum(dim=0) @ b_mat)

    for _ in range(max(1, int(steps))):
        s_b_cur = b_a @ w
        top_idx = torch.topk(s_b_cur, k=min(k_top, nb)).indices
        g_all = _pair_grad(h_a, b_a, w)
        g_hard = _pair_grad(h_a, b_a[top_idx], w)
        grad = 0.60 * g_all + 0.40 * g_hard + 2.0 * float(lam) * (w - w_init)
        g_n = float(grad.norm().item())
        if g_n > 1.0:
            grad = grad / g_n
        w = w - lr * grad
    return w / w.norm().clamp_min(1e-8)


def _continuous_rank(score: torch.Tensor, cal_sorted: torch.Tensor, k: float) -> torch.Tensor:
    n = cal_sorted.size(0)
    cs = cal_sorted.to(device=score.device, dtype=score.dtype)
    if n <= 1:
        c0 = cs[0] if n == 1 else torch.zeros((), device=score.device, dtype=score.dtype)
        return -0.5 * k * torch.tanh((score - c0) / 4.0)
    span = (cs[-1] - cs[0]).clamp_min(1e-6)
    scale = (span / math.sqrt(float(n))).clamp_min(1e-6)
    idx = torch.searchsorted(cs, score, right=True)
    idx_hi = idx.clamp(1, n - 1)
    lo_v, hi_v = cs[idx_hi - 1], cs[idx_hi]
    frac = ((score - lo_v) / (hi_v - lo_v).clamp_min(1e-8)).clamp(0.0, 1.0)
    r_mid = (float(n) - idx.float()) + (1.0 - frac)
    r_hi = -0.5 * k * torch.tanh((score - cs[-1]).clamp_min(0.0) / (4.0 * scale))
    r_lo = float(n) + (cs[0] - score).clamp_min(0.0) / scale
    return torch.where(score > cs[-1], r_hi, torch.where(score < cs[0], r_lo, r_mid))


def empirical_rrf_score(
    scores_list: Sequence[torch.Tensor],
    cal_sorted_list: Sequence[torch.Tensor],
    k: float = 60.0,
) -> torch.Tensor:
    """Scale-invariant empirical Reciprocal Rank Fusion sum_m 1 / (k + r_m(x)) via searchsorted."""
    if not scores_list or len(scores_list) != len(cal_sorted_list):
        raise ValueError("scores_list and cal_sorted_list must be non-empty with equal length")
    k_val = max(float(k), 1.0)
    total = torch.zeros_like(scores_list[0], dtype=torch.float32)
    for sc, cs in zip(scores_list, cal_sorted_list, strict=True):
        r_m = _continuous_rank(sc.float(), cs.float(), k_val)
        total = total + 1.0 / (k_val + r_m).clamp_min(1.0)
    return total
