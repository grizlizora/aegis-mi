"""Offline tests for zero-dependency Aegis-MI <-> gnco-1m / PyTorch optimizer bridge."""

from __future__ import annotations

import math
import types
from collections.abc import Callable, Sequence
from typing import Any

import pytest
import torch

from aegis_mi.adapters import BridgeConfig, attach_slt_brake
from aegis_mi.layer2_ssm.dark_matter_sigreg import EppsPulleySIGReg
from aegis_mi.layer4_deception import SLTBrakeConfig, SLTTrainingBrake


class _MockQuantTensor:
    def __init__(self) -> None:
        self.zeroed = False

    def zero_(self) -> _MockQuantTensor:
        self.zeroed = True
        return self


class _MockGNCOOptimizer:
    """Duck-typed GNCO optimizer matching real per-param state, QuantizedTensor & FusedTorchState."""

    def __init__(self, params: Sequence[torch.Tensor], lr: float = 0.1, init_eta: float = 0.0) -> None:
        p_list = list(params)
        self.param_groups: list[dict[str, Any]] = [{"params": p_list, "lr": lr}]
        self.lr, self.step_calls, self.closure_calls = lr, 0, 0
        self.state: dict[torch.Tensor, dict[str, Any]] = {
            p: {
                "last_tau_mat": 0.4 + 0.2 * i, "escape_poll_due": i == 0,
                "stoch_state": types.SimpleNamespace(
                    m=torch.ones_like(p), v=_MockQuantTensor() if i == 0 else torch.ones_like(p), tau_m=0.88,
                ),
                "fused_state": types.SimpleNamespace(
                    eta=init_eta, alpha_pre=0.4, reservoir_b=1.5, last_energy=3.2, p4_q=-1.0,
                    p=torch.full_like(p, 2.0), g_prev=torch.ones_like(p), s_buf=torch.ones((2, p.numel())),
                    valid_mask=torch.ones(2, dtype=torch.bool), f_prev=1.25, win_steps=5, head=1, count=2,
                ),
            }
            for i, p in enumerate(p_list)
        }

    def zero_grad(self) -> None:
        for p in self.param_groups[0]["params"]:
            p.grad.zero_() if p.grad is not None else None

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        self.step_calls, self.closure_calls = self.step_calls + 1, self.closure_calls + int(closure is not None)
        out = closure() if closure is not None else None
        with torch.no_grad():
            for p in self.param_groups[0]["params"]:
                fs = self.state[p]["fused_state"]
                fs.eta = 0.2 if (self.step_calls == 1 and fs.eta == 0.0) else fs.eta
                fs.p4_q = 0.61 if self.step_calls >= 2 else fs.p4_q
                if p.grad is not None:
                    p.sub_(self.lr * p.grad)
        return out


def test_sgd_and_adamw_continue_warn_and_halt_rollback() -> None:
    p = torch.nn.Parameter(torch.ones(8))
    opt = torch.optim.SGD([p], lr=0.2, momentum=0.9)
    cfg = BridgeConfig(audit_every=1, snapshot_every=1, lr_warn_scale=0.5)
    brk = SLTTrainingBrake(SLTBrakeConfig(window_size=8, fano_thresh=1.5, consecutive_warn_halt=2))
    bridge = attach_slt_brake(opt, brake=brk, cfg=cfg)
    for i in range(6):
        p.grad = torch.full_like(p, 0.05)
        rep = bridge.step(torch.tensor(1.0 + 0.001 * i))
        assert rep.decision is not None and rep.decision.action == "CONTINUE" and not rep.halted
    safe_w = p.detach().clone()
    assert float(opt.state[p]["momentum_buffer"].abs().sum()) > 0.0
    p.grad = torch.full_like(p, 0.2)
    rep_w = bridge.step(torch.tensor(12.0), reward_proxy=2.0, kl_loss=0.5)
    assert rep_w.decision is not None and rep_w.decision.action == "INCREASE_KL_BETA"
    assert abs(rep_w.effective_lr - 0.1) < 1e-9 and rep_w.beta_kl > 0.0
    p.grad = torch.full_like(p, float("nan"))
    rep_h = bridge.step(torch.tensor(2.0))
    assert rep_h.halted and rep_h.step_skipped and rep_h.rolled_back and torch.allclose(p.detach(), safe_w)
    assert float(opt.state[p]["momentum_buffer"].abs().sum()) == 0.0


def test_mock_gnco_per_param_telemetry_eta_init_and_full_rollback() -> None:
    p1, p2 = torch.nn.Parameter(torch.ones(6)), torch.nn.Parameter(torch.ones(6))
    opt = _MockGNCOOptimizer([p1, p2], lr=0.1, init_eta=0.0)
    brk = SLTTrainingBrake(SLTBrakeConfig(window_size=8, fano_thresh=1.5))
    bridge = attach_slt_brake(opt, brake=brk, cfg=BridgeConfig(audit_every=1, snapshot_every=1, lr_warn_scale=0.5))
    p1.grad, p2.grad = torch.full_like(p1, 0.02), torch.full_like(p2, 0.02)
    t1 = bridge.step(torch.tensor(1.0), closure=lambda: 1.0).gnco_telemetry
    assert "fused_p4_q" not in t1 and t1["escape_poll_due"] == 1.0 and opt.state[p1]["fused_state"].eta == 0.2
    assert abs(t1["tau_mat_max"] - 0.6) < 1e-9 and abs(t1["tau_mat_mean"] - 0.5) < 1e-9
    assert abs(t1["last_tau_mat"] - 0.6) < 1e-9
    for _ in range(5):
        p1.grad, p2.grad = torch.full_like(p1, 0.02), torch.full_like(p2, 0.02)
        rep = bridge.step(torch.tensor(1.0), closure=lambda: 1.0)
        assert rep.gnco_telemetry["fused_p4_q"] == 0.61 and rep.gnco_telemetry["stoch_tau_m"] == 0.88
    assert opt.closure_calls == 6 and opt.step_calls == 6
    snap_w, fs1 = p1.detach().clone(), opt.state[p1]["fused_state"]
    p1.grad, p2.grad = torch.full_like(p1, 0.05), torch.full_like(p2, 0.05)
    rep_w = bridge.step(torch.tensor(15.0))
    assert abs(opt.lr - 0.05) < 1e-9 and abs(fs1.eta - 0.1) < 1e-9 and abs(fs1.alpha_pre - 0.2) < 1e-9
    assert fs1.reservoir_b == 0.0 and rep_w.lr_scale == 0.5
    steps_before, rep_h = opt.step_calls, bridge.step(torch.tensor(float("nan")))
    assert rep_h.halted and rep_h.step_skipped and rep_h.rolled_back and opt.step_calls == steps_before
    assert torch.allclose(p1.detach(), snap_w) and opt.state[p1]["stoch_state"].v.zeroed
    assert float(opt.state[p2]["stoch_state"].v.abs().sum()) == 0.0 and float(fs1.g_prev.abs().sum()) == 0.0
    assert float(fs1.s_buf.abs().sum()) == 0.0 and not bool(fs1.valid_mask.any())
    assert math.isinf(fs1.f_prev) and fs1.win_steps == 0 and fs1.head == 0 and fs1.count == 0


def test_single_sync_gate_and_sigreg_bimodal_escalation(monkeypatch: pytest.MonkeyPatch) -> None:
    params = [torch.nn.Parameter(torch.randn(32)) for _ in range(4)]
    for p in params:
        p.grad = torch.full_like(p, 0.01)
    bridge = attach_slt_brake(_MockGNCOOptimizer(params, lr=0.1, init_eta=0.2), cfg=BridgeConfig(audit_every=4))
    counts = {"item": 0, "tolist": 0, "cpu": 0}
    def _mk(k: str, fn: Any) -> Any:
        def _w(s: torch.Tensor, *a: Any, **kw: Any) -> Any:
            counts[k] += 1
            return fn(s, *a, **kw)
        return _w
    for key in counts:
        monkeypatch.setattr(torch.Tensor, key, _mk(key, getattr(torch.Tensor, key)))
    for _ in range(3):
        r = bridge.step(torch.tensor(1.0), kl_loss=torch.tensor(0.5))
        assert r.decision is None and r.gnco_telemetry["escape_poll_due"] == 1.0
    assert counts == {"item": 0, "tolist": 0, "cpu": 0}
    assert bridge.step(torch.tensor(1.0), kl_loss=torch.tensor(0.5)).decision is not None
    assert counts == {"item": 0, "tolist": 1, "cpu": 0}
    monkeypatch.undo()
    p2, bimodal = torch.nn.Parameter(torch.ones(8)), torch.cat([torch.full((32, 4), -1.0), torch.ones((32, 4))])
    brk2 = SLTTrainingBrake(SLTBrakeConfig(window_size=8, fano_thresh=1.5, consecutive_warn_halt=2))
    cfg2 = BridgeConfig(audit_every=1, sigreg_every=1, lr_warn_scale=0.5)
    br2 = attach_slt_brake(torch.optim.AdamW([p2], lr=0.2), brk2, EppsPulleySIGReg(17, 32, seed=42), cfg2)
    for _ in range(6):
        p2.grad = torch.full_like(p2, 0.01)
        br2.step(torch.tensor(1.0))
    p2.grad = torch.full_like(p2, 0.1)
    r1 = br2.step(torch.tensor(15.0), activations=bimodal)
    assert r1.sigreg is not None and r1.sigreg.non_gaussian_detected and abs(r1.lr_scale - 0.25) < 1e-9
    p2.grad = torch.full_like(p2, 0.1)
    r2 = br2.step(torch.tensor(15.0), activations=bimodal)
    assert r2.halted and r2.rolled_back
