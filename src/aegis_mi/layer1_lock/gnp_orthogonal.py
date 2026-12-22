"""GNP orthogonal layers (cached Cayley/safe Householder), GroupSort/MaxMin & ConvexResidual."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from aegis_mi.contracts.device_dispatch import assert_finite_tensor, fp32_context
from aegis_mi.contracts.registry import PUZZLE_REGISTRY


@PUZZLE_REGISTRY.register("representation_mappers", "cayley_linear")
class CayleyLinear(nn.Module):
    """Exact orthogonal linear map W = (I - A)(I + A)^{-1} with eval() weight caching."""
    def __init__(self, dim: int, seed: int = 0) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = dim
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.raw_matrix = nn.Parameter(torch.randn(dim, dim, generator=gen) * (0.25 / math.sqrt(dim)))
        self.bias = nn.Parameter(torch.zeros(dim))
        self._cached_w: torch.Tensor | None = None
        self._cached_version: int = -1

    def orthogonal_weight(self) -> torch.Tensor:
        """Compute exact FP32 Cayley orthogonal matrix W; cached in eval() when weights unchanged."""
        ver, c = int(self.raw_matrix._version), self._cached_w
        if (
            not self.training and c is not None and self._cached_version == ver
            and c.device == self.raw_matrix.device and c.dtype == self.raw_matrix.dtype
        ):
            return c
        with fp32_context(self.raw_matrix.device):
            m = self.raw_matrix.float()
            skew, eye = 0.5 * (m - m.T), torch.eye(self.dim, device=m.device, dtype=torch.float32)
            weight = torch.linalg.solve(eye + skew, eye - skew).to(self.raw_matrix.dtype)
        if not self.training:
            self._cached_w, self._cached_version = weight.detach(), ver
            return self._cached_w
        self._cached_w, self._cached_version = None, -1
        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert_finite_tensor(x, "cayley_input")
        return x @ self.orthogonal_weight().transpose(0, 1) + self.bias


@PUZZLE_REGISTRY.register("representation_mappers", "householder_linear")
class HouseholderLinear(nn.Module):
    """Product of k Householder reflectors H_j = I - 2 v_j v_j^T / ||v_j||^2 (zero-vector safe)."""
    def __init__(self, dim: int, num_reflectors: int = 4, seed: int = 0) -> None:
        super().__init__()
        if dim <= 0 or num_reflectors <= 0:
            raise ValueError("dim and num_reflectors must be positive")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.vectors = nn.Parameter(torch.randn(num_reflectors, dim, generator=gen))

    def orthogonal_weight(self) -> torch.Tensor:
        with fp32_context(self.vectors.device):
            w = torch.eye(self.vectors.size(1), device=self.vectors.device, dtype=torch.float32)
            for v in self.vectors.float():
                v_sq = torch.dot(v, v)
                if float(v_sq.item()) > 1e-12:
                    w = w - (2.0 / v_sq) * torch.outer(v, v @ w)
        return w.to(self.vectors.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert_finite_tensor(x, "householder_input")
        with fp32_context(x.device):
            y = x.float()
            for v in self.vectors.float():
                v_sq = torch.dot(v, v)
                if float(v_sq.item()) > 1e-12:
                    y = y - (2.0 / v_sq) * (y @ v).unsqueeze(-1) * v
        return y.to(x.dtype)


@PUZZLE_REGISTRY.register("representation_mappers", "groupsort")
class GroupSort(nn.Module):
    """Norm-preserving 1-Lipschitz GroupSort (MaxMin when group_size=2; dense in Lip_1)."""
    def __init__(self, group_size: int = 2) -> None:
        super().__init__()
        if group_size < 2:
            raise ValueError(f"group_size must be >= 2, got {group_size}")
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert_finite_tensor(x, "groupsort_input")
        if x.size(-1) % self.group_size != 0:
            raise ValueError(f"Last dim {x.size(-1)} not divisible by {self.group_size}")
        sorted_vals, _ = torch.sort(x.reshape(*x.shape[:-1], -1, self.group_size), dim=-1, descending=True)
        return sorted_vals.reshape_as(x)


class ConvexResidual(nn.Module):
    """Convex residual x_{l+1} = alpha * x_l + (1 - alpha) * F(x_l), eliminating 2^L blowup."""
    def __init__(self, block: nn.Module, init_alpha: float = 0.5) -> None:
        super().__init__()
        if not (0.0 < init_alpha < 1.0):
            raise ValueError("init_alpha must lie strictly in (0, 1)")
        self.block, logit = block, math.log(init_alpha / (1.0 - init_alpha))
        self.alpha_logit = nn.Parameter(torch.tensor(logit, dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_logit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.alpha.to(dtype=x.dtype, device=x.device)
        return a * x + (1.0 - a) * self.block(x)


def build_exact_abs_network() -> nn.Module:
    """Exact 1-Lipschitz f(x) = |x| via MaxMin(GroupSort) with ||grad f||_2 = 1 a.e."""
    s = 1.0 / math.sqrt(2.0)

    class _ExactAbsMaxMin(nn.Module):
        w_in: torch.Tensor
        w_out: torch.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.gs = GroupSort(2)
            self.register_buffer("w_in", torch.tensor([[s], [-s]], dtype=torch.float32))
            self.register_buffer("w_out", torch.tensor([[s, -s]], dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x @ self.w_in.to(device=x.device, dtype=x.dtype).T
            return self.gs(h) @ self.w_out.to(device=x.device, dtype=x.dtype).T

    return _ExactAbsMaxMin()
