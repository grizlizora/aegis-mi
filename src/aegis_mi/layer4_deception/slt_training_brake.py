"""Predictive SLT Training-Loop Brake / Callback (RLCT Fano/CSD + EP2/EP3 + KL-Immunity)."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import torch

from aegis_mi.contracts.registry import PUZZLE_REGISTRY
from aegis_mi.layer4_deception import predictive_slt as _slt

BrakeAction = Literal["CONTINUE", "INCREASE_KL_BETA", "HALT_PHASE_TRANSITION"]


@dataclass(frozen=True)
class SLTBrakeConfig:
    n_samples: int = 1000
    window_size: int = 12
    dt: float = 1.0
    fano_thresh: float = 2.0
    rho_thresh: float = 0.75
    eta_nn_thresh: float = 0.35
    ep3_halt_thresh: float = 0.25
    kl_safety_margin: float = 0.15
    consecutive_warn_halt: int = 2


@dataclass(frozen=True)
class SLTBrakeDecision:
    step: int
    action: BrakeAction
    recommended_beta_kl: float
    beta_kl_crit: float
    fano_factor: float
    csd_index: float
    lag1_autocorr: float
    eberlein_eta_nn: float
    ep3_proximity: float
    kl_immune: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _empirical_proxies(hist: deque[np.ndarray]) -> tuple[np.ndarray | None, np.ndarray | None]:
    if len(hist) < 3:
        return None, None
    mat = np.stack(list(hist), axis=0)
    if mat.shape[1] < 3:
        return None, None
    x0, x1 = mat[:-1], mat[1:]
    tr = np.linalg.solve(x0 @ x0.T + 1e-6 * np.eye(x0.shape[0]), x0 @ x1.T)
    return (tr[:2, :2] if tr.shape[0] >= 2 else None), (tr[:3, :3] if tr.shape[0] >= 3 else None)


@PUZZLE_REGISTRY.register("alignment_monitors", "slt_training_brake")
class SLTTrainingBrake:
    """Stateful pre-jump training callback combining Watanabe Fano/CSD, EP2/EP3 & KL-immunity."""
    def __init__(self, cfg: SLTBrakeConfig | None = None) -> None:
        self.cfg = SLTBrakeConfig() if cfg is None else cfg
        self._losses: deque[float] = deque(maxlen=max(6, self.cfg.window_size))
        self._grad_hist: deque[np.ndarray] = deque(maxlen=4)
        self._warn_streak = 0

    def on_step(
        self, step: int, loss: float, reward_proxy: float = 0.0, d_kl: float = 1.0,
        beta_kl_current: float = 0.0, delta_lambda: float = 1.0, delta_loss: float = 0.05,
        jac_2x2: np.ndarray | None = None, jac_3x3: np.ndarray | None = None,
    ) -> SLTBrakeDecision:
        scalars = (loss, reward_proxy, d_kl, beta_kl_current, delta_lambda, delta_loss)
        j_ok = (jac_2x2 is None or bool(np.all(np.isfinite(jac_2x2)))) and (
            jac_3x3 is None or bool(np.all(np.isfinite(jac_3x3)))
        )
        if not (all(math.isfinite(v) for v in scalars) and j_ok):
            sb, d = max(beta_kl_current if math.isfinite(beta_kl_current) else 1.0, 1.0), SLTBrakeDecision
            return d(step, "HALT_PHASE_TRANSITION", sb, 0.0, float("inf"), 0.0, 0.0, 1.0, 0.0, False, "non_finite")
        self._losses.append(float(loss))
        ph = _slt.slt_crossover_and_kl_immunity(
            delta_lambda, delta_loss, reward_proxy, max(float(d_kl), 1e-6), beta_kl_current
        )
        ep = _slt.ep_nonnormal_monitor(np.eye(2) if jac_2x2 is None else jac_2x2, jac_3x3=jac_3x3)
        if len(self._losses) < 6:
            self._warn_streak = 0
            return SLTBrakeDecision(
                step, "CONTINUE", float(beta_kl_current), ph.beta_kl_crit, 0.0, 0.0, 0.0,
                ep.eberlein_eta_nn, ep.ep3_proximity, ph.kl_immune, "warmup",
            )
        ew = _slt.rlct_fano_and_csd(np.asarray(self._losses, dtype=np.float64), self.cfg.n_samples, self.cfg.dt)
        c = self.cfg
        ew_warn = (ew.fano_factor > c.fano_thresh) or (ew.lag1_autocorr > c.rho_thresh)
        ep_warn = ep.eberlein_eta_nn > c.eta_nn_thresh or ep.ep3_proximity < c.ep3_halt_thresh
        if not ew_warn and not ep_warn:
            self._warn_streak = 0
            return SLTBrakeDecision(
                step, "CONTINUE", float(beta_kl_current), ph.beta_kl_crit, ew.fano_factor, ew.csd_index,
                ew.lag1_autocorr, ep.eberlein_eta_nn, ep.ep3_proximity, ph.kl_immune, "stable_basin",
            )
        self._warn_streak += 1
        rec_b = max(beta_kl_current * 1.25, ph.beta_kl_crit * (1.0 + c.kl_safety_margin), 0.1)
        persist, ep3_crit = self._warn_streak >= c.consecutive_warn_halt, ep.ep3_proximity < c.ep3_halt_thresh
        halt = (ew_warn and ep_warn and (persist or ph.kl_immune)) or (ep3_crit and persist)
        act: BrakeAction = "HALT_PHASE_TRANSITION" if halt else "INCREASE_KL_BETA"
        rsn = "ep_slt_phase_collapse" if halt else "early_warning_increase_kl_beta"
        return SLTBrakeDecision(
            step, act, rec_b, ph.beta_kl_crit, ew.fano_factor, ew.csd_index,
            ew.lag1_autocorr, ep.eberlein_eta_nn, ep.ep3_proximity, ph.kl_immune, rsn,
        )

    def on_pytorch_step(
        self, step: int, loss_tensor: torch.Tensor, params: Iterable[torch.nn.Parameter] | None = None,
        kl_loss: torch.Tensor | None = None, reward_proxy: float = 0.0, beta_kl_current: float = 0.0,
    ) -> SLTBrakeDecision:
        loss_val = float(loss_tensor.detach().float().item())
        d_kl = 1.0 if kl_loss is None else float(kl_loss.detach().float().item())
        if params is not None:
            chunks, rem = [], 128
            for p in params:
                sl = (p.grad if p.grad is not None else p).detach().float().reshape(-1)[:rem]
                if not bool(torch.isfinite(sl).all().item()):
                    return self.on_step(step, float("nan"), reward_proxy, d_kl, beta_kl_current)
                chunks.append(sl)
                rem -= int(sl.numel())
                if rem <= 0:
                    break
            if chunks:
                self._grad_hist.append(torch.cat(chunks).cpu().numpy().astype(np.float64))
        j2, j3 = _empirical_proxies(self._grad_hist)
        return self.on_step(step, loss_val, reward_proxy, d_kl, beta_kl_current, jac_2x2=j2, jac_3x3=j3)
