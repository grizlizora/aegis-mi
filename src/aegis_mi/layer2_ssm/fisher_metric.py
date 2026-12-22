"""Low-rank Pullback Fisher Metric via SVD of centered weighted Jacobian B (zero O(C^2) cov_p)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from aegis_mi.contracts.device_dispatch import assert_finite_tensor, fp32_context
from aegis_mi.contracts.registry import PUZZLE_REGISTRY


@dataclass(frozen=True)
class FisherMetricResult:
    """Low-rank pullback Fisher matrix and active functional eigenspace."""

    metric: torch.Tensor
    eigenvalues: torch.Tensor
    eigenvectors: torch.Tensor
    effective_rank: int

    def fisher_norm(self, delta: torch.Tensor) -> float:
        """Compute sqrt(delta^T G_h delta) in FP32."""
        v = delta.detach().float().reshape(-1)
        quad = float(torch.dot(v, self.metric.float() @ v).clamp_min(0.0).item())
        return quad**0.5

    def project_active(self, x: torch.Tensor) -> torch.Tensor:
        """Map activations into Fisher-weighted active coordinates sqrt(Lambda_k) U_k^T x."""
        k = max(1, self.effective_rank)
        vals = self.eigenvalues[:k].clamp_min(0.0).sqrt()
        vecs = self.eigenvectors[:, :k]
        return (x.float() @ vecs.to(x.device)) * vals.to(x.device)


@PUZZLE_REGISTRY.register("representation_mappers", "pullback_fisher")
def compute_pullback_fisher(
    logits_fn: Callable[[torch.Tensor], torch.Tensor],
    h: torch.Tensor,
    rank_tol_ratio: float = 1e-4,
) -> FisherMetricResult:
    """Compute exact FP32 pullback Fisher G_h = B^T B via SVD of B = sqrt(p) * (J - 1(p^T J))."""
    assert_finite_tensor(h, "fisher_h")
    with fp32_context(h.device):
        h_vec = h.detach().float().reshape(-1).clone().requires_grad_(True)
        logits = logits_fn(h_vec.unsqueeze(0)).squeeze(0).float()
        assert_finite_tensor(logits, "fisher_logits")
        probs = torch.softmax(logits, dim=-1).detach()
        n_cls = logits.numel()
        jac_rows = []
        for c in range(n_cls):
            if not logits[c].requires_grad:
                jac_rows.append(torch.zeros_like(h_vec))
                continue
            (grad_c,) = torch.autograd.grad(
                logits[c], h_vec, retain_graph=(c < n_cls - 1), allow_unused=True
            )
            jac_rows.append(torch.zeros_like(h_vec) if grad_c is None else grad_c.detach())
        jac = torch.stack(jac_rows, dim=0)  # [C, D]
        # Zero O(C^2) cov_p & zero O(C^2) SVD U allocation when C >= D; vh is always [D, D]
        mean_j = probs @ jac  # [D]
        b_mat = probs.clamp_min(0.0).sqrt().unsqueeze(1) * (jac - mean_j.unsqueeze(0))  # [C, D]
        _, s_vals, vh = torch.linalg.svd(b_mat, full_matrices=(n_cls < h_vec.numel()))
        d = h_vec.numel()
        eigvals = torch.zeros(d, device=h_vec.device, dtype=torch.float32)
        eigvals[: s_vals.numel()] = s_vals.square()
        eigvecs = vh.transpose(0, 1)  # [D, D]
        g_h = (eigvecs * eigvals.unsqueeze(0)) @ eigvecs.transpose(0, 1)
        g_h = 0.5 * (g_h + g_h.transpose(0, 1))
        top = float(eigvals[0].item()) if eigvals.numel() > 0 else 0.0
        eff_rank = int((eigvals > max(1e-10, top * rank_tol_ratio)).sum().item()) if top > 0.0 else 0
    return FisherMetricResult(
        metric=g_h.detach(),
        eigenvalues=eigvals.detach(),
        eigenvectors=eigvecs.detach(),
        effective_rank=eff_rank,
    )
