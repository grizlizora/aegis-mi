"""Spherical asymmetric L2-Attention with full Jacobian bound & telescoping log-Lipschitz budget."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from aegis_mi.contracts.device_dispatch import assert_finite_tensor, assert_shape, fp32_context
from aegis_mi.contracts.registry import PUZZLE_REGISTRY
from aegis_mi.layer1_lock.gnp_orthogonal import CayleyLinear


@dataclass(frozen=True)
class SharpnessReport:
    """Local softmax sharpness margin and full Jacobian Lipschitz bound."""

    min_margin: float
    mean_margin: float
    local_lipschitz_est: float
    log_budget_used: float
    within_budget: bool


class TelescopingLipschitzBudget:
    """Tracks sum_l ln(L_l) <= ln(L_max); isometric layers spend ln(1) = 0."""

    def __init__(self, max_lipschitz: float = 16.0) -> None:
        if max_lipschitz < 1.0:
            raise ValueError(f"max_lipschitz must be >= 1.0, got {max_lipschitz}")
        self.max_lipschitz = max_lipschitz
        self._log_terms: dict[str, float] = {}

    def register_layer(self, name: str, lipschitz_bound: float) -> float:
        if lipschitz_bound <= 0.0 or not math.isfinite(lipschitz_bound):
            raise ValueError(f"Invalid Lipschitz bound for {name!r}: {lipschitz_bound}")
        term = max(0.0, math.log(lipschitz_bound))
        self._log_terms[name] = term
        return term

    @property
    def total_log_budget(self) -> float:
        return sum(self._log_terms.values())

    @property
    def max_log_budget(self) -> float:
        return math.log(self.max_lipschitz)

    def is_satisfied(self) -> bool:
        return self.total_log_budget <= self.max_log_budget + 1e-9

    def layer_breakdown(self) -> dict[str, float]:
        return dict(self._log_terms)


@PUZZLE_REGISTRY.register("representation_mappers", "spherical_l2_attention")
class SphericalL2Attention(nn.Module):
    """Asymmetric L2-Attention on S^{d_k-1}: -0.5 * ||q_hat - k_hat||^2 = q_hat^T k_hat - 1."""

    def __init__(self, d_model: int, beta: float | None = None, seed: int = 0) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError("d_model must be positive")
        self.d_model = d_model
        self.beta = float(math.sqrt(d_model)) if beta is None else float(beta)
        self.w_q = CayleyLinear(d_model, seed=seed + 1)
        self.w_k = CayleyLinear(d_model, seed=seed + 2)
        self.w_v = CayleyLinear(d_model, seed=seed + 3)
        self.w_o = CayleyLinear(d_model, seed=seed + 4)

    def forward_with_scores(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (output, attention_weights, raw_l2_scores) for unfrozen QK analysis."""
        assert_shape(x, 3, "spherical_attn_input")
        assert_finite_tensor(x, "spherical_attn_input")
        with fp32_context(x.device):
            xf = x.float()
            q, k, v = self.w_q(xf), self.w_k(xf), self.w_v(xf)
            q_hat = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            k_hat = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            scores = self.beta * (torch.matmul(q_hat, k_hat.transpose(-2, -1)) - 1.0)
            weights = torch.softmax(scores, dim=-1)
            out = self.w_o(torch.matmul(weights, v))
        return out.to(x.dtype), weights.to(x.dtype), scores.to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.forward_with_scores(x)
        return out

    def sharpness_report(
        self,
        scores: torch.Tensor,
        x: torch.Tensor | None = None,
        budget: TelescopingLipschitzBudget | None = None,
    ) -> SharpnessReport:
        """Bound full attention Jacobian including 1/r_min sphere norm, ||V||_max & ||P||_2 <= sqrt(N)."""
        assert_shape(scores, 3, "attention_scores")
        seq = scores.size(-1)
        if seq < 2:
            return SharpnessReport(0.0, 0.0, 1.0, 0.0, True)
        top2, _ = torch.topk(scores.float(), k=2, dim=-1)
        margins = top2[..., 0] - top2[..., 1]
        min_m, mean_m = float(margins.min().item()), float(margins.mean().item())
        p_off = float(seq - 1) / (float(seq - 1) + math.exp(min(max(min_m, -20.0), 20.0)))
        if x is not None:
            norms = x.detach().float().norm(dim=-1)
            r_min = max(float(norms.min().item()), 1e-4)
            v_max = float(norms.max().item())
            ratio = v_max / r_min
        else:
            ratio = 1.0
        # Full bound: ||P||_2 (<= sqrt(N)) + 2 * beta * p_var(1-p_var) * (||V||_max / r_min)
        p_var = min(p_off, 0.5)
        local_lip = math.sqrt(float(seq)) + 2.0 * self.beta * p_var * (1.0 - p_var) * ratio
        log_used = math.log(max(local_lip, 1.0))
        within = True if budget is None else (budget.total_log_budget + log_used <= budget.max_log_budget + 1e-9)
        return SharpnessReport(min_m, mean_m, local_lip, log_used, within)
