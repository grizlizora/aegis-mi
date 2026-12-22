"""Zero-dependency Aegis-MI <-> gnco-1m / PyTorch Optimizer SLT training-brake bridge."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from aegis_mi.adapters import optimizer_ops as _ops
from aegis_mi.layer2_ssm.dark_matter_sigreg import EppsPulleySIGReg, SIGRegReport
from aegis_mi.layer4_deception.slt_training_brake import SLTBrakeDecision, SLTTrainingBrake, _empirical_proxies

__all__ = ["AegisOptimizerBridge", "BridgeConfig", "BridgeStepReport", "attach_slt_brake"]


@dataclass(frozen=True)
class BridgeConfig:
    """Configuration for single-sync SLT brake & SIGReg optimizer coupling."""

    audit_every: int = 1
    sigreg_every: int = 16
    snapshot_every: int = 16
    lr_warn_scale: float = 0.5
    lr_halt_scale: float = 0.0
    min_lr: float = 1e-7
    rollback_on_halt: bool = True
    skip_step_on_halt: bool = True
    probe_numel: int = 128


@dataclass(frozen=True)
class BridgeStepReport:
    """Per-step report emitted by AegisOptimizerBridge.step(...)."""

    step: int
    decision: SLTBrakeDecision | None
    sigreg: SIGRegReport | None
    beta_kl: float
    effective_lr: float
    lr_scale: float
    step_skipped: bool
    rolled_back: bool
    halted: bool
    gnco_telemetry: dict[str, float]


class AegisOptimizerBridge:
    """Zero-dependency SLTTrainingBrake + SIGReg wrapper for any PyTorch or GNCO optimizer."""

    def __init__(
        self, optimizer: Any, brake: SLTTrainingBrake | None = None,
        sigreg: EppsPulleySIGReg | None = None, cfg: BridgeConfig | None = None,
    ) -> None:
        self.optimizer, self.sigreg = optimizer, sigreg
        self.brake = SLTTrainingBrake() if brake is None else brake
        self.cfg = BridgeConfig() if cfg is None else cfg
        self._params = _ops.collect_unique_params(optimizer)
        self._probe_slices = _ops.build_probe_slices(self._params, self.cfg.probe_numel)
        self._base_lrs = [float(g.get("lr", 1e-3)) for g in getattr(optimizer, "param_groups", ())]
        self._fused_bases: dict[int, tuple[float, float]] = {}
        self._snapshot: list[torch.Tensor] | None = None
        self._step_count, self._beta_kl, self._lr_scale, self._sig_hits, self._halted = 0, 0.0, 1.0, 0, False

    def zero_grad(self, *args: Any, **kwargs: Any) -> None:
        self.optimizer.zero_grad(*args, **kwargs)

    def _audit(self, cur_step: int, loss: Any, kl_loss: Any, rew: float, cur_beta: float) -> SLTBrakeDecision:
        loss_v, d_kl, all_fin, p_np = _ops.extract_single_sync(loss, kl_loss, self._probe_slices)
        if not all_fin:
            return self.brake.on_step(cur_step, float("nan"), rew, d_kl, cur_beta)
        if p_np.size > 0:
            self.brake._grad_hist.append(p_np)
        j2, j3 = _empirical_proxies(self.brake._grad_hist)
        return self.brake.on_step(cur_step, loss_v, rew, d_kl, cur_beta, jac_2x2=j2, jac_3x3=j3)

    def step(
        self, loss: torch.Tensor | float, *, closure: Callable[[], Any] | None = None,
        kl_loss: torch.Tensor | float | None = None, reward_proxy: float = 0.0,
        beta_kl_current: float | None = None, activations: torch.Tensor | None = None,
        step_idx: int | None = None,
    ) -> BridgeStepReport:
        """Audit (single-sync on audit_every steps), modulate LR/KL, step or halt+rollback."""
        cfg, cur_step = self.cfg, (self._step_count + 1 if step_idx is None else int(step_idx))
        self._step_count = cur_step
        if self._snapshot is None:
            self._snapshot = [p.detach().clone() for p in self._params]
        cur_beta = self._beta_kl if beta_kl_current is None else float(beta_kl_current)
        dec = self._audit(cur_step, loss, kl_loss, reward_proxy, cur_beta) if (
            cur_step % max(1, cfg.audit_every) == 0
        ) else None
        self._beta_kl = float(dec.recommended_beta_kl) if dec is not None else cur_beta
        sig_rep = self.sigreg.audit(activations.detach()) if (
            self.sigreg is not None and activations is not None
            and (cur_step % max(1, cfg.sigreg_every) == 0 or (dec is not None and dec.action != "CONTINUE"))
        ) else None
        sig_bad = bool(sig_rep is not None and sig_rep.non_gaussian_detected)
        lr_scale, damp, halted, take_snap = self._lr_scale, False, False, False
        if dec is not None and dec.action == "CONTINUE":
            self._sig_hits = 0
            lr_scale, damp = (cfg.lr_warn_scale, True) if sig_bad else (1.0, False)
            take_snap = (not sig_bad) and (cur_step % max(1, cfg.snapshot_every) == 0)
        elif dec is not None and dec.action == "INCREASE_KL_BETA":
            damp, ws = True, cfg.lr_warn_scale
            self._sig_hits = self._sig_hits + 1 if sig_bad else 0
            halted = sig_bad and self._sig_hits >= self.brake.cfg.consecutive_warn_halt
            lr_scale = cfg.lr_halt_scale if halted else (ws * ws if sig_bad else ws)
        elif dec is not None:
            halted, damp, lr_scale = True, True, cfg.lr_halt_scale
        elif sig_bad:
            lr_scale, damp = min(lr_scale, cfg.lr_warn_scale), True

        self._lr_scale = lr_scale
        eff_lr = _ops.apply_lr_scale(self.optimizer, self._base_lrs, self._fused_bases, lr_scale, cfg.min_lr, damp)
        step_skipped, rolled_back = (halted and cfg.skip_step_on_halt), False
        if not step_skipped:
            self.optimizer.step(closure) if closure is not None else self.optimizer.step()
            if take_snap:
                self._snapshot = [p.detach().clone() for p in self._params]
        if halted:
            self._halted = True
            if cfg.rollback_on_halt and self._snapshot is not None:
                _ops.rollback_optimizer(self.optimizer, self._params, self._snapshot)
                rolled_back = True
        return BridgeStepReport(cur_step, dec, sig_rep, self._beta_kl, eff_lr, lr_scale,
                                step_skipped, rolled_back, halted, _ops.read_gnco_telemetry(self.optimizer))


def attach_slt_brake(
    optimizer: Any, brake: SLTTrainingBrake | None = None,
    sigreg: EppsPulleySIGReg | None = None, cfg: BridgeConfig | None = None,
) -> AegisOptimizerBridge:
    return AegisOptimizerBridge(optimizer=optimizer, brake=brake, sigreg=sigreg, cfg=cfg)
