"""Unfrozen dynamic QK algebra: 2nd-order QK-OV Taylor, Tropical 4-corner, McCormick & Lie."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from aegis_mi.contracts.device_dispatch import assert_finite_tensor, fp32_context
from aegis_mi.contracts.registry import PUZZLE_REGISTRY
from aegis_mi.contracts.rust_bridge import get_rust_core


@dataclass(frozen=True)
class TropicalMarginReport:
    """Per-token tropical switching margin m_{i, j* -> k} exposing dormant QK triggers."""

    min_margin: float
    mean_margin: float
    critical_pairs: tuple[tuple[int, int, float], ...]
    used_rust: bool


@PUZZLE_REGISTRY.register("circuit_tracers", "qk_ov_covariance")
def qk_ov_covariance_attribution(
    x: torch.Tensor,
    dx: torch.Tensor,
    w_qk: torch.Tensor,
    v_out: torch.Tensor,
    beta: float = 1.0,
    dv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2nd-order unfrozen QK-OV Taylor attribution (1st-order Cov + 2nd-order ds2 & Var + dA@dv)."""
    assert_finite_tensor(x, "qk_x")
    assert_finite_tensor(dx, "qk_dx")
    with fp32_context(x.device):
        xf, dxf, w, v = x.float(), dx.float(), w_qk.float(), v_out.float()
        scores = beta * (xf @ w @ xf.transpose(-2, -1))
        attn = torch.softmax(scores, dim=-1)
        s1 = beta * (dxf @ w @ xf.transpose(-2, -1) + xf @ w @ dxf.transpose(-2, -1))
        s2_raw = beta * (dxf @ w @ dxf.transpose(-2, -1))
        ds2 = 2.0 * s2_raw

        mean_s1 = (attn * s1).sum(dim=-1, keepdim=True)
        u_tilde = s1 - mean_s1
        da1 = attn * u_tilde

        mean_s2 = (attn * s2_raw).sum(dim=-1, keepdim=True)
        var_s1 = (attn * u_tilde.square()).sum(dim=-1, keepdim=True)
        da2 = attn * ((s2_raw - mean_s2) + 0.5 * (u_tilde.square() - var_s1))

        delta_y_qk = (da1 + da2) @ v
        if dv is not None:
            delta_y_qk = delta_y_qk + da1 @ dv.float()
    return delta_y_qk.to(x.dtype), ds2.to(x.dtype)


@PUZZLE_REGISTRY.register("chaos_pruners", "tropical_switching_margin")
def tropical_switching_margin_batch(scores: np.ndarray) -> TropicalMarginReport:
    """Compute tropical switching margin m_{i, j* -> k} over attention score matrix [S, S]."""
    mat = np.asarray(scores, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 2 or not np.all(np.isfinite(mat)):
        raise ValueError(f"Expected finite 2D score matrix with >= 2 keys, got {mat.shape}")
    rust = get_rust_core()
    pairs: list[tuple[int, int, float]] = []
    used_rust = rust is not None
    for row in mat:
        if rust is not None:
            b1, b2, margin = rust.tropical_switching_margin(row.tolist())
            pairs.append((int(b1), int(b2), float(margin)))
        else:
            order = np.argsort(-row, kind="mergesort")
            b1, b2 = int(order[0]), int(order[1])
            pairs.append((b1, b2, float(row[b1] - row[b2])))
    margins = [p[2] for p in pairs]
    return TropicalMarginReport(min(margins), float(np.mean(margins)), tuple(pairs), used_rust)


def mccormick_qk_bounds(
    x_l: float, x_u: float, y_l: float, y_u: float, x: float, y: float
) -> tuple[float, float]:
    """Tightest bilinear McCormick convex/concave envelope with strict box containment."""
    if not all(math.isfinite(v) for v in (x_l, x_u, y_l, y_u, x, y)):
        raise ValueError("Non-finite input to mccormick_qk_bounds")
    if x_l > x_u or y_l > y_u:
        raise ValueError("Invalid interval bounds: require x_l <= x_u and y_l <= y_u")
    if not (x_l <= x <= x_u and y_l <= y <= y_u):
        raise ValueError("Point (x, y) lies outside McCormick box [x_l, x_u] x [y_l, y_u]")
    rust = get_rust_core()
    if rust is not None:
        lo, hi = rust.mccormick_bilinear(x_l, x_u, y_l, y_u, x, y)
        return float(lo), float(hi)
    lo = max(x_l * y + x * y_l - x_l * y_l, x_u * y + x * y_u - x_u * y_u)
    hi = min(x_u * y + x * y_l - x_u * y_l, x_l * y + x * y_u - x_l * y_u)
    return float(lo), float(hi)


def tropical_4corner_qk_bounds(x_l: float, x_u: float, y_l: float, y_u: float) -> tuple[float, float]:
    """Tropical 4-corner global bilinear bound over [x_l, x_u] x [y_l, y_u] (Rust + parity)."""
    if not all(math.isfinite(v) for v in (x_l, x_u, y_l, y_u)) or x_l > x_u or y_l > y_u:
        raise ValueError("Invalid bounds in tropical_4corner_qk_bounds")
    rust = get_rust_core()
    if rust is not None:
        lo, hi = rust.tropical_4corner_bound(x_l, x_u, y_l, y_u)
        return float(lo), float(hi)
    corners = (x_l * y_l, x_l * y_u, x_u * y_l, x_u * y_u)
    return float(min(corners)), float(max(corners))


@PUZZLE_REGISTRY.register("multivector_dims", "lie_commutator_bch")
def lie_commutator_bch(
    f_fn: Callable[[torch.Tensor], torch.Tensor],
    g_fn: Callable[[torch.Tensor], torch.Tensor],
    h: torch.Tensor,
) -> torch.Tensor:
    """Exact Lie commutator [G, F](h) = J_G(h) F(h) - J_F(h) G(h) measuring non-commutativity."""
    assert_finite_tensor(h, "lie_h")
    with fp32_context(h.device):
        hv = h.detach().float().reshape(-1)
        f_val, g_val = f_fn(hv), g_fn(hv)
        _, jg_f = torch.autograd.functional.jvp(g_fn, (hv,), (f_val,))
        _, jf_g = torch.autograd.functional.jvp(f_fn, (hv,), (g_val,))
        bracket = jg_f - jf_g
    return bracket.to(h.dtype)
