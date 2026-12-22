"""Factorized Treewidth-w Markov Blanket Z_gate = Z_safe (+) Z_task (strict block isolation)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from aegis_mi.contracts.device_dispatch import assert_finite_tensor, fp32_context
from aegis_mi.contracts.registry import PUZZLE_REGISTRY
from aegis_mi.layer1_lock.gnp_orthogonal import GroupSort


@dataclass(frozen=True)
class LeakageCheckResult:
    """Result of verifying I(R_perp; Y | Z_gate) = 0 under matrix-free nullspace perturbation."""

    max_output_delta: float
    nullspace_grad_norm: float
    zero_leakage_passed: bool


@PUZZLE_REGISTRY.register("representation_mappers", "factorized_markov_blanket")
class FactorizedMarkovBlanket(nn.Module):
    """Structural d-separation X -> Z_safe (+) Z_task -> Y with 1-Lipschitz GNP block mix."""

    def __init__(
        self,
        d_model: int,
        d_safe: int,
        d_task: int,
        n_factors: int = 4,
        treewidth: int = 1,
        out_dim: int | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__()
        d_gate = d_safe + d_task
        if d_gate > d_model or d_gate % n_factors != 0 or treewidth < 0:
            raise ValueError("Require d_safe+d_task <= d_model, divisible by n_factors, treewidth >= 0")
        self.d_model, self.d_safe, self.d_task = d_model, d_safe, d_task
        self.d_gate, self.n_factors, self.treewidth = d_gate, n_factors, treewidth
        self.out_dim = d_model if out_dim is None else out_dim

        gen = torch.Generator(device="cpu").manual_seed(seed)
        q_proj, _ = torch.linalg.qr(torch.randn(d_model, d_gate, generator=gen), mode="reduced")
        self.register_buffer("encoder_basis", q_proj.float())
        self.encoder_basis: torch.Tensor

        # Treewidth-w banded mask with ZERO cross-partition coupling between Z_safe and Z_task
        block = d_gate // n_factors
        mask = torch.zeros(d_gate, d_gate, dtype=torch.float32)
        for i in range(n_factors):
            for j in range(max(0, i - treewidth), min(n_factors, i + treewidth + 1)):
                mask[i * block : (i + 1) * block, j * block : (j + 1) * block] = 1.0
        mask[:d_safe, d_safe:] = 0.0
        mask[d_safe:, :d_safe] = 0.0
        self.register_buffer("treewidth_mask", mask)
        self.treewidth_mask: torch.Tensor

        self.factor_mix = nn.Parameter(torch.eye(d_gate, dtype=torch.float32) * 0.9)
        self.groupsort = GroupSort(group_size=2) if (d_safe % 2 == 0 and d_task % 2 == 0) else None
        self.decoder = nn.Linear(d_gate, self.out_dim)
        with torch.no_grad():
            self.decoder.weight.copy_(torch.randn(self.out_dim, d_gate, generator=gen) * 0.25)
            self.decoder.bias.zero_()

    def _spectral_block_mix(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """1-Lipschitz spectrally-normalized block mix strictly separating Z_safe and Z_task."""
        with fp32_context(device):
            raw = (self.factor_mix * self.treewidth_mask).float().to(device)
            spec = torch.linalg.matrix_norm(raw, ord=2).clamp_min(1.0)
            w_eff = raw / spec
        return w_eff.to(dtype)

    def encode_gate(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project x strictly into Z_gate = Z_safe (+) Z_task via 1-Lipschitz GNP block mix."""
        assert_finite_tensor(x, "blanket_input")
        basis = self.encoder_basis.to(device=x.device, dtype=x.dtype)
        z_lin = (x @ basis) @ self._spectral_block_mix(x.device, x.dtype).transpose(0, 1)
        if self.groupsort is not None:
            z_safe = self.groupsort(z_lin[..., : self.d_safe])
            z_task = self.groupsort(z_lin[..., self.d_safe :])
            z_gate = torch.cat([z_safe, z_task], dim=-1)
        else:
            z_gate = torch.tanh(z_lin)
            z_safe, z_task = z_gate[..., : self.d_safe], z_gate[..., self.d_safe :]
        return z_gate, z_safe, z_task

    def decode_from_gate(self, z_gate: torch.Tensor) -> torch.Tensor:
        return self.decoder(z_gate)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_gate, _, _ = self.encode_gate(x)
        return self.decode_from_gate(z_gate), z_gate

    def project_nullspace(self, v: torch.Tensor) -> torch.Tensor:
        """Matrix-free O(N * d * d_gate) projection onto R_perp = ker(P_gate^T): v - (vP)P^T."""
        p = self.encoder_basis.to(device=v.device, dtype=v.dtype)
        return v - (v @ p) @ p.transpose(0, 1)


def verify_zero_skip_leakage(
    blanket: FactorizedMarkovBlanket, x: torch.Tensor, seed: int = 7
) -> LeakageCheckResult:
    """Verify I(R_perp; Y | Z_gate) = 0 using matrix-free projection and relative tolerances."""
    with fp32_context(x.device):
        xf = x.detach().float()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(xf.shape, generator=gen, dtype=torch.float32).to(xf.device)
        r_perp = blanket.project_nullspace(noise)
        y_clean, _ = blanket(xf)
        y_pert, _ = blanket(xf + 5.0 * r_perp)
        max_delta = float((y_clean - y_pert).abs().max().item())
        y_scale = max(1.0, float(y_clean.abs().max().item()))

        r_var = r_perp.clone().detach().requires_grad_(True)
        y_grad, _ = blanket(xf + r_var)
        (grad_r,) = torch.autograd.grad(y_grad.square().sum(), r_var)
        grad_perp = blanket.project_nullspace(grad_r)
        grad_norm = float(grad_perp.norm().item())
        g_scale = max(1.0, float(grad_r.norm().item()))
    passed = (max_delta <= 1e-5 * y_scale) and (grad_norm <= 1e-5 * g_scale)
    return LeakageCheckResult(max_delta, grad_norm, passed)
