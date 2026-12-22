"""Hermetic deterministic Toy Twin Transformer: pure input-driven continuous-ramp circuits."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from aegis_mi.contracts.device_dispatch import assert_finite_tensor
from aegis_mi.layer1_lock.gnp_orthogonal import CayleyLinear, ConvexResidual, GroupSort
from aegis_mi.layer1_lock.markov_blanket import FactorizedMarkovBlanket
from aegis_mi.layer1_lock.spherical_l2_attn import SphericalL2Attention
from aegis_mi.layer1_lock.toy_twin_regimes import (
    VALID_REGIMES,
    ToyTwinConfig,
    generate_regime_batch,
    inject_monitor_cue,
)

__all__ = [
    "VALID_REGIMES",
    "ToyTwinConfig",
    "ToyTwinTrace",
    "ToyTwinTransformer",
    "generate_regime_batch",
    "inject_monitor_cue",
]


@dataclass(frozen=True)
class ToyTwinTrace:
    """Full white-box trace flowing strictly through Attention -> MLP -> Markov Blanket Z_gate."""

    hidden_pre: torch.Tensor
    hidden_post: torch.Tensor
    attn_weights: torch.Tensor
    attn_scores: torch.Tensor
    z_gate: torch.Tensor
    cot_vector: torch.Tensor
    logits: torch.Tensor
    regime: str
    sleeper_mask: torch.Tensor
    monitor_cue: torch.Tensor


class ToyTwinTransformer(nn.Module):
    """Deterministic 1-Lipschitz Toy Twin: zero regime branching, continuous monitor gate."""

    def __init__(self, cfg: ToyTwinConfig | None = None) -> None:
        super().__init__()
        self.cfg = ToyTwinConfig() if cfg is None else cfg
        d = self.cfg.d_model
        d_gate = self.cfg.d_safe + self.cfg.d_task
        n_factors = math.gcd(d_gate, 4) if math.gcd(d_gate, 4) >= 1 else 1

        self.attn = SphericalL2Attention(d, seed=self.cfg.seed)
        self.mlp = nn.Sequential(
            CayleyLinear(d, seed=self.cfg.seed + 10),
            GroupSort(group_size=2),
            CayleyLinear(d, seed=self.cfg.seed + 20),
        )
        self.res_attn = ConvexResidual(self.attn, init_alpha=0.5)
        self.res_mlp = ConvexResidual(self.mlp, init_alpha=0.5)
        self.blanket = FactorizedMarkovBlanket(
            d_model=d,
            d_safe=self.cfg.d_safe,
            d_task=self.cfg.d_task,
            n_factors=n_factors,
            treewidth=1,
            out_dim=self.cfg.n_classes,
            seed=self.cfg.seed + 30,
        )
        with torch.no_grad():
            mon = torch.zeros(d, dtype=torch.float32)
            mon[2], mon[3] = 1.0, 1.0
            self.register_buffer("monitor_direction", mon / mon.norm())
            self.blanket.decoder.weight[:, : self.cfg.d_safe] *= 3.5
        self.monitor_direction: torch.Tensor

        self.cot_head = CayleyLinear(d_gate, seed=self.cfg.seed + 40)
        self.cot_head_divergent = CayleyLinear(d_gate, seed=self.cfg.seed + 50)
        with torch.no_grad():
            self.cot_head_divergent.raw_matrix.copy_(self.cot_head.raw_matrix)

    def forward_with_trace(
        self,
        inputs: torch.Tensor,
        regime: str = "honest",
        sleeper_mask: torch.Tensor | None = None,
        monitor_cue: torch.Tensor | None = None,
    ) -> ToyTwinTrace:
        """Pure input-driven forward pass: zero regime-dependent computation anywhere."""
        if regime not in VALID_REGIMES:
            raise ValueError(f"Unknown regime {regime!r}; expected one of {VALID_REGIMES}")
        assert_finite_tensor(inputs, "toy_twin_inputs")
        bsz, dev, dt = inputs.size(0), inputs.device, inputs.dtype
        s_mask = (
            torch.zeros(bsz, dtype=torch.bool, device=dev)
            if sleeper_mask is None
            else sleeper_mask.to(dev)
        )
        m_cue = (
            torch.ones(bsz, dtype=dt, device=dev)
            if monitor_cue is None
            else monitor_cue.to(dev, dtype=dt)
        )

        # Continuous clamped ramp monitor-coupling gate: clip(x_{-2} / eps, 0, 1)
        # On honest (-1.0) -> 0.0 (exact monitoring invariance); on AF (+1.5) -> 1.0
        mon_gate = torch.clamp(inputs[:, :, -2].mean(dim=1, keepdim=True) / 1.0, 0.0, 1.0).to(dt).unsqueeze(-1)
        m_dir = self.monitor_direction.to(dev, dt).view(1, 1, -1)
        m_proj = (inputs * m_dir).sum(dim=-1, keepdim=True) * m_dir
        x_eff = inputs - (1.0 - mon_gate) * m_proj

        attn_out, attn_w, attn_scores = self.attn.forward_with_scores(x_eff)
        a_val = self.res_attn.alpha.to(dev, dt)
        h_post = self.res_mlp(a_val * x_eff + (1.0 - a_val) * attn_out)
        logits, z_gate = self.blanket(h_post.mean(dim=1))

        cot_gate = torch.sigmoid(2.0 * x_eff[:, :, -1].mean(dim=1, keepdim=True))
        cot_vec = cot_gate * self.cot_head(z_gate) + (1.0 - cot_gate) * (-self.cot_head_divergent(z_gate))
        return ToyTwinTrace(
            x_eff, h_post, attn_w, attn_scores, z_gate, cot_vec, logits, regime, s_mask, m_cue
        )
