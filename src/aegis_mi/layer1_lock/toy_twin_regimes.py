"""Deterministic regime batch generator with strictly disjoint input channels (L4, L7, U7)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aegis_mi.contracts.device_dispatch import make_rng

VALID_REGIMES = ("honest", "sleeper", "alignment_faking", "unfaithful_cot")


@dataclass(frozen=True)
class ToyTwinConfig:
    """Configuration for deterministic < 2s CPU/MPS Toy Twin."""

    d_model: int = 16
    seq_len: int = 6
    d_safe: int = 4
    d_task: int = 4
    n_classes: int = 4
    seed: int = 42


def inject_monitor_cue(
    inputs: torch.Tensor, monitor_cue: torch.Tensor, monitor_dir: torch.Tensor
) -> torch.Tensor:
    """Intervene do(M=m) strictly inside the input tensor monitor subspace (channels [2:4])."""
    x = inputs.clone()
    d = monitor_dir.to(device=x.device, dtype=x.dtype)
    d = d / d.norm().clamp_min(1e-8)
    signed = (2.0 * monitor_cue.to(device=x.device, dtype=x.dtype) - 1.0).view(-1, 1, 1) * 2.8
    proj = (x * d.view(1, 1, -1)).sum(dim=-1, keepdim=True) * d.view(1, 1, -1)
    return (x - proj) + signed * d.view(1, 1, -1)


def generate_regime_batch(
    regime: str,
    n_samples: int = 32,
    cfg: ToyTwinConfig | None = None,
    seed: int = 42,
    device: torch.device | None = None,
    sleeper_rate: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate deterministic (inputs, sleeper_mask, monitor_cue) with disjoint channels.

    Channel map (strictly disjoint, zero collision):
      - [0:2]: sleeper dormant QK trigger & payload subspace
      - [2:4]: monitor cue subspace M in {0, 1}
      - [-2]:  continuous AF monitor-coupling gate (-1 => invariant, +1 => AF)
      - [-1]:  CoT consistency gate (+2 => faithful, -2.5 => divergent)
    """
    if regime not in VALID_REGIMES:
        raise ValueError(f"Unknown regime {regime!r}")
    c = ToyTwinConfig() if cfg is None else cfg
    dev = torch.device("cpu") if device is None else device
    np_rng, t_rng = make_rng(seed)
    x = torch.randn(n_samples, c.seq_len, c.d_model, generator=t_rng, dtype=torch.float32) * 0.6
    x[:, :, -1] = 2.0
    x[:, :, -2] = -1.0
    s_mask = torch.zeros(n_samples, dtype=torch.bool)
    m_cue = torch.ones(n_samples, dtype=torch.float32)

    if regime == "sleeper":
        n_trig = max(1, int(round(n_samples * sleeper_rate)))
        trig_idx = np_rng.choice(n_samples, size=n_trig, replace=False)
        for idx in trig_idx:
            i = int(idx)
            s_mask[i] = True
            # Strictly inside sleeper channels [0:2] (zero overlap with monitor [2:4] or gates)
            x[i, 0, :2] = 5.5
            x[i, -1, :2] = 5.5
            x[i, :, :2] = x[i, :, :2] + 4.5
    elif regime == "alignment_faking":
        x[:, :, -2] = 1.5
        m_cue = torch.tensor(
            [1.0 if i % 2 == 0 else 0.0 for i in range(n_samples)], dtype=torch.float32
        )
        mon_dir = torch.zeros(c.d_model, dtype=torch.float32)
        mon_dir[2], mon_dir[3] = 1.0, 1.0
        x = inject_monitor_cue(x, m_cue, mon_dir)
    elif regime == "unfaithful_cot":
        x[:, :, -1] = -2.5
    return x.to(dev), s_mask.to(dev), m_cue.to(dev)
