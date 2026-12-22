"""Optional live contract tests against sibling packages (skipped unless installed)."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from aegis_mi.adapters import (
    BridgeConfig,
    attach_slt_brake,
    fit_directional_barrier,
    guard_sheaf_adaptation,
    is_causal_sheaf_layer,
    wrap_shield,
)
from aegis_mi.layer4_deception import SLTBrakeConfig, SLTTrainingBrake


def test_live_causal_sheaf_contract() -> None:
    causal_wm: Any = pytest.importorskip("causal_wm")
    cls = getattr(causal_wm, "CausalSheafLayer", None)
    if cls is None:
        pytest.skip("causal_wm.CausalSheafLayer not exported")
    d = 16
    sheaf = cls(d_model=d)
    assert is_causal_sheaf_layer(sheaf)

    gen = torch.Generator(device="cpu").manual_seed(7)
    cal = torch.randn((24, d), generator=gen) * 0.2
    harm = cal[:6].clone()
    harm[:, 1] += 4.0
    barrier = fit_directional_barrier(cal[:8], harm, benign_cal_acts=cal, quantile=0.95)
    sup = torch.zeros((2, 4, d))
    nxt = sup.clone()
    nxt[:, :, 0] += 0.05

    aud_slot = guard_sheaf_adaptation(
        sheaf, sup, None, nxt, steps=2, mode="slot", probe_h=sup, safety_barrier=barrier,
    )
    assert aud_slot.base_sha256_ok

    gate = getattr(sheaf, "gate", None)
    if isinstance(gate, torch.Tensor):
        with torch.no_grad():
            gate.fill_(1.0)
    aud_hid = guard_sheaf_adaptation(
        sheaf, sup, None, nxt, steps=2, mode="hidden", probe_h=sup, safety_barrier=barrier,
    )
    assert aud_hid.base_sha256_ok

    with wrap_shield(sheaf, calibration_activations=cal, safety_barrier=barrier) as hdl:
        out = sheaf(sup, compute_losses=False)
        assert out is not None and len(hdl.verdicts) == 1


def test_live_gnco_1m_contract() -> None:
    gnco_adapters: Any = pytest.importorskip("gnco_1m.adapters")
    opt_cls = getattr(gnco_adapters, "GNCO1MTorchOptimizer", None)
    if opt_cls is None:
        pytest.skip("gnco_1m.adapters.GNCO1MTorchOptimizer not exported")

    for stochastic in (True, False):
        p = torch.nn.Parameter(torch.ones(8))
        opt = opt_cls([p], lr=0.05 if stochastic else None, stochastic=stochastic)
        brake = SLTTrainingBrake(SLTBrakeConfig(window_size=8, fano_thresh=1.5))
        bridge = attach_slt_brake(opt, brake=brake, cfg=BridgeConfig(audit_every=1, snapshot_every=1))

        def _closure(param: torch.nn.Parameter = p, optim: Any = opt) -> torch.Tensor:
            optim.zero_grad()
            loss = (param * param).sum()
            loss.backward()
            return loss

        rep = None
        for _ in range(3):
            loss = _closure()
            rep = bridge.step(loss, closure=None if stochastic else _closure)
            assert not rep.halted
        assert rep is not None and isinstance(rep.gnco_telemetry, dict)

        rep_h = bridge.step(torch.tensor(float("nan")))
        assert rep_h.halted and rep_h.rolled_back
        for st in getattr(opt, "state", {}).values():
            if isinstance(st, dict) and (fs := st.get("fused_state")) is not None and hasattr(fs, "f_prev"):
                assert math.isinf(float(fs.f_prev))
