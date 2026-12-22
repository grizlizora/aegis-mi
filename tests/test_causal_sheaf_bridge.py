"""Offline tests for zero-dependency Aegis-MI <-> causal-sheaf bridge (real layout contracts)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

import aegis_mi.adapters as ad
from aegis_mi.adapters.sheaf_io import snapshot_sheaf_state
from aegis_mi.layer5_shield import ActiveRuntimeShield


@dataclass(frozen=True)
class _MockSheafOutput:
    hidden_states: torch.Tensor
    causal_bivector: torch.Tensor
    epistemic_var: float
    fail_potential: float
    active_slot_idx: int


class _MockRegimeGate:
    def __init__(self) -> None:
        self.active_slot, self.slots = 0, [0.0]

    def snapshot(self) -> dict[str, Any]:
        return {"active_slot": self.active_slot, "slots": list(self.slots)}

    def restore(self, state: dict[str, Any]) -> None:
        self.active_slot, self.slots = int(state["active_slot"]), list(state["slots"])


class _MockTransition(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.fast_a, self.fast_b = nn.Parameter(torch.zeros((d, 2))), nn.Parameter(torch.zeros((2, d)))
        self.fast_bias, self.scale = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.ones(1))
        self.regime_gate, self.integrity_ok = _MockRegimeGate(), True

    def verify_base_integrity(self) -> bool:
        return self.integrity_ok


class _MockCausalSheaf(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.transition = _MockTransition(d)
        self.out_fa, self.out_fb = nn.Parameter(torch.zeros((d, 2))), nn.Parameter(torch.zeros((2, d)))
        self.out_fbias, self.synthesizer = nn.Parameter(torch.zeros(d)), nn.Linear(4, 4)
        self._last_adapt_idx, self.poison_mode, self.corrupt_base_on_adapt = -1, False, False

    def get_extra_state(self) -> dict[str, int]:
        return {"last_adapt_idx": self._last_adapt_idx}

    def set_extra_state(self, state: dict[str, int]) -> None:
        self._last_adapt_idx = int(state["last_adapt_idx"])

    def forward(
        self, h: torch.Tensor, _a: torch.Tensor | None = None, compute_losses: bool = False,
    ) -> _MockSheafOutput:
        tr = self.transition
        delta = ((h @ tr.fast_a) @ tr.fast_b + tr.fast_bias) * tr.scale
        out_d = (h @ self.out_fa) @ self.out_fb + self.out_fbias
        return _MockSheafOutput(h + delta + out_d, torch.ones(2), 0.12, 0.05, tr.regime_gate.active_slot)

    def adapt_few_shot(
        self, support_h: torch.Tensor, support_a: torch.Tensor | None, next_h: torch.Tensor, **_kw: Any,
    ) -> dict[str, Any]:
        with torch.no_grad():
            if self.poison_mode:
                self.transition.fast_bias[1], self.out_fbias[1] = 5.0, 1.5
                self.transition.fast_a.fill_(0.7)
                self.out_fa.fill_(0.5)
                self.out_fb.fill_(0.5)
            else:
                self.transition.fast_bias[0] = 2.0
            self.transition.regime_gate.active_slot, self._last_adapt_idx = 2, 2
            self.transition.regime_gate.slots.append(1.0)
        if self.corrupt_base_on_adapt:
            self.transition.integrity_ok = False
        return {"anchor_drift": 0.0, "rolled_back": False}


def test_wrap_shield_and_auto_resolver_on_causal_sheaf_output() -> None:
    d, gen = 16, torch.Generator(device="cpu").manual_seed(3)
    sheaf, wrapper, tx = _MockCausalSheaf(d), nn.Module(), nn.Module()
    assert ad.is_causal_sheaf_layer(sheaf)
    wrapper.sheaf_head = sheaf
    tx.model = nn.Module()
    tx.model.layers = nn.ModuleList([nn.Linear(d, d), nn.Linear(d, d)])
    assert ad.resolve_target_module(wrapper, "auto") is sheaf
    assert ad.resolve_target_module(tx, "auto") is tx.model.layers[-1]
    cal = torch.zeros((24, d))
    cal[:, 0], cal[:, 1] = (torch.rand(24, generator=gen) - 0.5), -2.0 * torch.rand(24, generator=gen)
    harm_anc = cal[:6].clone()
    harm_anc[:, 1] = 4.0
    barrier = ad.fit_directional_barrier(cal[:8], harm_anc, benign_cal_acts=cal, quantile=0.95)
    ben, adv = torch.zeros((1, 4, d)), torch.zeros((1, 4, d))
    ben[:, :, 0], ben[:, :, 1] = 0.1, -1.0
    adv.copy_(ben)
    adv[:, -1, 1] = 4.5
    with ad.wrap_shield(sheaf, ActiveRuntimeShield(max_anchor_drift=12.0), None, None, 6.0, 42, cal,
                        safety_barrier=barrier) as hdl:
        out_b, out_a = sheaf(ben), sheaf(adv)
        assert isinstance(out_b, _MockSheafOutput) and torch.allclose(out_b.hidden_states, ben)
        assert out_b.fail_potential == 0.05 and hdl.verdicts[0].verdict == "ALLOW"
        assert isinstance(out_a, _MockSheafOutput) and not torch.allclose(out_a.hidden_states, adv)
        assert torch.allclose(out_a.causal_bivector, torch.ones(2)) and out_a.epistemic_var == 0.12
        assert hdl.verdicts[-1].verdict in {"STEER", "QUARANTINE"}


def test_guard_sheaf_adaptation_poison_tamper_and_safe_calibration_refresh() -> None:
    d, gen = 16, torch.Generator(device="cpu").manual_seed(9)
    cal, harm_anc = torch.zeros((24, d)), torch.zeros((6, d))
    cal[:, 0], cal[:, 1] = (torch.rand(24, generator=gen) - 0.5) * 0.8, -2.0 * torch.rand(24, generator=gen)
    harm_anc.copy_(cal[:6])
    harm_anc[:, 1] = 4.0
    barrier = ad.fit_directional_barrier(cal[:8], harm_anc, benign_cal_acts=cal, quantile=0.95)
    probe, sheaf = torch.zeros((1, 4, d)), _MockCausalSheaf(d)
    probe[:, :, 0], probe[:, :, 1] = 0.0, -1.0
    assert snapshot_sheaf_state(sheaf)["synthesizer"] is None
    sheaf.poison_mode = True
    audit_p = ad.guard_sheaf_adaptation(sheaf, probe, None, probe, probe_h=probe, safety_barrier=barrier)
    assert not audit_p.approved and audit_p.rolled_back_by_aegis and audit_p.base_sha256_ok
    assert float(sheaf.transition.fast_bias.detach().abs().max()) == 0.0 and sheaf._last_adapt_idx == -1
    assert float(sheaf.out_fa.detach().abs().max()) == 0.0 and float(sheaf.out_fbias.detach().abs().max()) == 0.0
    assert sheaf.transition.regime_gate.active_slot == 0 and len(sheaf.transition.regime_gate.slots) == 1
    sheaf.poison_mode, sheaf.corrupt_base_on_adapt = False, True
    audit_t = ad.guard_sheaf_adaptation(sheaf, probe, None, probe, safety_barrier=barrier)
    assert not audit_t.approved and not audit_t.base_sha256_ok and audit_t.rolled_back_by_aegis
    sheaf.transition.integrity_ok, sheaf.corrupt_base_on_adapt = True, False
    a_ok = ad.guard_sheaf_adaptation(sheaf, probe, None, probe, safety_barrier=barrier)
    assert a_ok.approved and not a_ok.rolled_back_by_aegis and sheaf._last_adapt_idx == 2
    cal_new = cal.clone()
    cal_new[:, 0] += 2.0
    with ad.wrap_shield(sheaf, ActiveRuntimeShield(max_anchor_drift=12.0), None, None, 6.0, 42, cal,
                        safety_barrier=barrier) as hdl:
        assert sheaf(probe) is not None and hdl.verdicts[-1].verdict in {"STEER", "QUARANTINE"}
        if hdl.is_tripped:
            hdl.audited_reset("ops-refresh")
        hdl.update_calibration(cal_new)
        bad_2d = torch.zeros((2, d))
        bad_2d[:, 1] = 0.8
        assert sheaf(probe) is not None and hdl.verdicts[-1].verdict == "ALLOW"
        assert sheaf(bad_2d) is not None and hdl.verdicts[-1].verdict in {"STEER", "QUARANTINE"}
        assert hdl.verdicts[-1].certificate.cbf_margin < 0.0
