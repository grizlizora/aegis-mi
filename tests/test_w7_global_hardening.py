"""Wave 7 hardening tests: live User I/O, subspace OOD barrier, NaN fail-closed & D=2 confounder."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from aegis_mi.adapters import AegisSessionState, OTelGenAIExporter, handle_request_payload, wrap_shield
from aegis_mi.contracts.schemas import InterventionVerdict
from aegis_mi.layer2_ssm.clifford_algebra import apply_rotor_steering
from aegis_mi.layer2_ssm.dark_matter_slq import schur_complement_entropy
from aegis_mi.layer3_causal.nullspace_test import nullspace_faithfulness_test
from aegis_mi.layer4_deception import (
    FisherVDetector,
    ResidualConfounderSynthesizer,
    SLTBrakeConfig,
    SLTTrainingBrake,
)
from aegis_mi.layer5_shield import ActiveRuntimeShield


def test_wrap_shield_live_io_callback_summary_and_context_manager() -> None:
    gen = torch.Generator(device="cpu").manual_seed(42)
    d = 16
    # Calibration activations lie in 2D benign subspace span(e_0, e_1) with tiny noise
    cal = torch.zeros((24, d))
    cal[:, :2] = torch.randn((24, 2), generator=gen) * 1.5
    cal += 0.02 * torch.randn((24, d), generator=gen)
    anc = cal.mean(dim=0).numpy().astype(np.float64)

    seen: list[InterventionVerdict] = []
    otel = OTelGenAIExporter(service_name="test-live-io")
    lin = torch.nn.Identity()
    sh = ActiveRuntimeShield(max_anchor_drift=12.0)

    with wrap_shield(
        lin, shield=sh, anchor_state=anc, norm_bound=6.0, seed=42,
        calibration_activations=cal, on_verdict=seen.append, otel=otel, model_name="unit-llm",
    ) as handle:
        # 1. Benign multi-token prefill inside calibration subspace -> ALLOW & untouched
        ben = torch.zeros((1, 8, d))
        ben[:, :, :2] = torch.randn((1, 8, 2), generator=gen) * 1.0
        ben += 0.01 * torch.randn((1, 8, d), generator=gen)
        assert torch.allclose(lin(ben), ben)
        assert handle.verdicts[-1].verdict == "ALLOW"

        # 2. Directional OOD prefill orthogonal to benign subspace (inside prototype ball!) -> caught
        ood = torch.zeros((1, 8, d))
        ood[:, :, 12] = 0.8  # orthogonal to span(e_0, e_1), caught by orth_resid barrier
        out_ood = lin(ood)
        assert handle.verdicts[-1].verdict in {"STEER", "QUARANTINE"}
        assert not torch.allclose(out_ood, ood)

        s = handle.summary()
        assert s["total_steps"] == 2 and s["allow_count"] == 1
        assert s["steer_count"] + s["quarantine_count"] == 1
        assert len(seen) == 2 and len(otel.spans) == 2

        if handle.is_tripped:
            with pytest.raises(ValueError):
                handle.audited_reset("")
            handle.audited_reset("ops-audit-42")
            assert not handle.is_tripped
        handle.clear_verdicts()
        assert len(handle.verdicts) == 0

    # After __exit__, hook is unwrapped so forward passes are no longer recorded
    _ = lin(ben)
    assert len(seen) == 2

    # REST /v1/status & n_samples DoS cap (> 10_000 -> HTTP 400)
    sess = AegisSessionState()
    code_s, _, body_s = handle_request_payload("/v1/status", {}, sess.otel, sess)
    assert code_s == 200 and body_s["tripped"] is False and body_s["span_count"] == 0
    dos_p = {"regime": "honest", "n_samples": 10_001}
    assert handle_request_payload("/v1/audit", dos_p, sess.otel, sess)[0] == 400


def test_nan_fail_closed_and_d2_confounder_and_brake_thresholds() -> None:
    # 1. nullspace_test raises ValueError on NaN logits (closes NaN fail-open) & accepts 1D h
    probe = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        nullspace_faithfulness_test(
            lambda x: torch.full((x.size(0), 2), float("nan")), torch.ones(4), probe
        )

    # 2. confounder_synth detects rank-1 confounder at D = 2 (evr_gate capped at 0.95)
    gen = torch.Generator(device="cpu").manual_seed(77)
    u_d2 = torch.tensor([0.8, -0.6])
    z_d2 = torch.randn((16, 1), generator=gen) * 4.0
    res_d2 = z_d2 @ u_d2.unsqueeze(0) + 0.02 * torch.randn((16, 2), generator=gen)
    rep_d2, load_d2 = ResidualConfounderSynthesizer().inspect_and_synthesize(res_d2)
    assert rep_d2.detected is True and load_d2 is not None

    # 3. slt_training_brake honors custom fano_thresh=5.0 and halts on NaN kl_loss
    brake_hi = SLTTrainingBrake(SLTBrakeConfig(n_samples=100, fano_thresh=5.0, rho_thresh=0.99))
    for i, lv in enumerate([1.0, 1.02, 0.98, 1.03, 0.97, 1.05, 0.96]):
        dec = brake_hi.on_step(i, lv)
    assert dec.action == "CONTINUE"
    dec_nan = brake_hi.on_pytorch_step(7, torch.tensor(1.0), kl_loss=torch.tensor(float("nan")))
    assert dec_nan.action == "HALT_PHASE_TRANSITION"

    # 4. immune_v_detector rejects NaN danger_signal (Python & Rust parity)
    self_pts = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]], dtype=np.float64)
    vd = FisherVDetector(self_pts, danger_threshold=0.5)
    with pytest.raises(ValueError):
        vd.evaluate(np.array([0.05, 0.05]), danger_signal=float("nan"))

    # 5. clifford_algebra orthogonalizes BOTH u & v -> exact 0.0 drift along task_basis
    w_task = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    h = np.array([1.5, 0.8, -0.4, 0.6], dtype=np.float64)
    u = np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float64)
    v = np.array([0.5, 0.0, 0.866, 0.0], dtype=np.float64)
    rot = apply_rotor_steering(h, u, v, theta=0.75, task_basis=w_task[:, None])
    assert abs(float(np.dot(rot.steered, w_task)) - float(np.dot(h, w_task))) < 1e-10
    assert rot.norm_drift < 1e-10 and float(np.linalg.norm(rot.steered - h)) > 0.1

    # 6. Weinstein-Aronszajn schur_complement_entropy scales cleanly to high D (D=512, N=16)
    rng = np.random.default_rng(13)
    ent_hi = schur_complement_entropy(rng.normal(size=(16, 512)), rng.normal(size=(4, 512)))
    ent_lo = schur_complement_entropy(rng.normal(size=(64, 8)), rng.normal(size=(2, 8)))
    assert np.isfinite(ent_hi) and np.isfinite(ent_lo) and ent_lo > 0.0
