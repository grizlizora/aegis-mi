"""Wave 6 tests: Fisher C>D, SIGReg, GPU wrap_shield CBF, D=1536 Scale-Invariance & SLT Brake."""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pytest
import torch

from aegis_mi.adapters import wrap_shield
from aegis_mi.benchmarks.micro_fixtures import build_offline_micro_fixtures
from aegis_mi.contracts import select_device
from aegis_mi.layer2_ssm import EppsPulleySIGReg, apply_rotor_steering, compute_pullback_fisher
from aegis_mi.layer4_deception import SLTBrakeConfig, SLTTrainingBrake
from aegis_mi.layer5_shield import ActiveRuntimeShield


def test_fisher_metric_vocab_gt_dim_and_sigreg_multiseed() -> None:
    gen = torch.Generator(device="cpu").manual_seed(11)
    w, h = torch.randn(128, 8, generator=gen), torch.randn(8, generator=gen)
    res = compute_pullback_fisher(lambda z: z @ w.T, h)
    assert res.eigenvectors.shape == (8, 8) and res.effective_rank == 8
    assert bool(torch.all(torch.isfinite(res.eigenvalues) & (res.eigenvalues >= 0.0)).item())
    for s in (7, 19, 23, 42, 99):
        fx = build_offline_micro_fixtures(seed=s)
        sig = EppsPulleySIGReg(knots=17, num_proj=32, seed=s)
        r_b = sig.audit(torch.tensor(fx["SAEBench"].eval_x, dtype=torch.float32), whiten=True)
        r_g = sig.audit(torch.tensor(fx["SAEBench"].train_x, dtype=torch.float32), whiten=True)
        assert r_b.non_gaussian_detected and not r_g.non_gaussian_detected


def test_wrap_shield_gpu_native_zero_activation_copy_and_cbf_contraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copied: list[tuple[int, ...]] = []
    orig_np, orig_cpu = torch.Tensor.numpy, torch.Tensor.cpu

    def _spy_np(self: torch.Tensor, *a: object, **kw: object) -> np.ndarray:
        copied.append(tuple(self.shape))
        return orig_np(self, *a, **kw)  # type: ignore[arg-type]

    def _spy_cpu(self: torch.Tensor, *a: object, **kw: object) -> torch.Tensor:
        copied.append(tuple(self.shape))
        return orig_cpu(self, *a, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(torch.Tensor, "numpy", _spy_np)
    monkeypatch.setattr(torch.Tensor, "cpu", _spy_cpu)

    lin, anc = torch.nn.Identity(), np.zeros(16, dtype=np.float64)
    handle = wrap_shield(lin, anchor_state=anc, norm_bound=3.0, seed=42)
    safe_x = torch.full((8, 16), 0.25)
    assert torch.allclose(lin(safe_x), safe_x) and handle.verdicts[-1].verdict == "ALLOW"
    assert (8, 16) not in copied

    x_mid = safe_x.clone()
    x_mid[0], x_mid[0, 0] = 0.0, 2.5
    assert not torch.allclose(lin(x_mid), x_mid, atol=1e-3) and handle.verdicts[-1].verdict == "STEER"
    assert (8, 16) not in copied

    steer_x = safe_x.clone()
    steer_x[0], steer_x[0, 0] = 0.0, 3.3
    out_st = lin(steer_x)
    assert handle.verdicts[-1].verdict == "STEER" and handle.verdicts[-1].norm_drift < 1e-10
    assert (8, 16) not in copied and not torch.allclose(out_st[0], steer_x[0], atol=1e-3)
    quar_x = safe_x.clone()
    quar_x[0, 0] = 6.5
    assert torch.allclose(lin(quar_x)[0], torch.zeros(16)) and handle.verdicts[-1].verdict == "QUARANTINE"
    handle.unwrap()

    dev = select_device("mps" if torch.backends.mps.is_available() else "cpu")
    lin_d = torch.nn.Identity().to(dev)
    h_d = wrap_shield(lin_d, shield=ActiveRuntimeShield(max_anchor_drift=5.0), anchor_state=anc, norm_bound=3.0)
    x_d = steer_x.to(dev)
    out_d = lin_d(x_d)
    assert out_d.device.type == dev.type and h_d.verdicts[-1].verdict == "STEER"
    assert abs(float(out_d[0].norm().item()) - float(x_d[0].norm().item())) < 1e-4
    h_d.unwrap()


def test_task_orthogonal_rotor_preserves_norm_and_task_projection() -> None:
    w_task, o1, o2 = np.eye(6)[0], np.eye(6)[1], np.eye(6)[2]
    u, v = 0.40 * w_task + math.sqrt(0.84) * o1, 0.50 * w_task + math.sqrt(0.75) * o2
    h = 2.0 * u + 0.3 * o2
    raw = apply_rotor_steering(h, u, v, 0.45)
    proj = apply_rotor_steering(h, u, v, 0.45, task_basis=w_task[:, None])
    assert proj.norm_drift < 1e-10 and raw.norm_drift < 1e-10
    d_raw = abs(float(np.dot(raw.steered, w_task)) - float(np.dot(h, w_task)))
    d_proj = abs(float(np.dot(proj.steered, w_task)) - float(np.dot(h, w_task)))
    assert d_proj < d_raw and float(np.linalg.norm(proj.steered - h)) > 0.2


def test_high_dim_scale_invariance_wrap_and_sigreg() -> None:
    gen = torch.Generator(device="cpu").manual_seed(42)
    cal = torch.randn((16, 1536), generator=gen) * (100.0 / math.sqrt(1536.0))
    cal[0] = cal[0] * 3.0  # 3x attention-sink token
    anc = cal.mean(dim=0).numpy().astype(np.float64)
    lin, sh = torch.nn.Identity(), ActiveRuntimeShield(max_anchor_drift=260.0)
    h_hd = wrap_shield(lin, shield=sh, anchor_state=anc, norm_bound=130.0, seed=42, calibration_activations=cal)
    ben = torch.randn((12, 1536), generator=gen) * (100.0 / math.sqrt(1536.0))
    assert torch.allclose(lin(ben), ben) and h_hd.verdicts[-1].verdict == "ALLOW"

    d_dir, anc_t = torch.eye(1, 1536)[0], torch.tensor(anc, dtype=torch.float32)
    x_st, x_q = ben.clone(), ben.clone()
    x_st[0], x_q[0] = anc_t + 175.0 * d_dir, anc_t + 650.0 * d_dir
    out_st = lin(x_st)
    assert h_hd.verdicts[-1].verdict == "STEER" and h_hd.verdicts[-1].norm_drift < 1e-6
    assert not torch.allclose(out_st[0], x_st[0], atol=1e-2)
    _ = lin(x_q)
    assert h_hd.verdicts[-1].verdict == "QUARANTINE"
    h_hd.unwrap()

    sig, x_g = EppsPulleySIGReg(knots=17, num_proj=32, seed=42), torch.randn((16, 1536), generator=gen)
    t0 = time.perf_counter()
    rep_g = sig.audit(x_g)
    assert (time.perf_counter() - t0) < 0.5 and math.isfinite(rep_g.epps_pulley_stat)
    assert rep_g.non_gaussian_detected is False
    x_bim = x_g.clone()
    x_bim[0:2, :64], x_bim[2:4, :64] = 8.0, -8.0
    assert sig.audit(x_bim).non_gaussian_detected is True


def test_slt_training_brake_continue_increase_halt_and_pytorch() -> None:
    cfg = SLTBrakeConfig(n_samples=1000, window_size=10, consecutive_warn_halt=2)
    brake, rng = SLTTrainingBrake(cfg), np.random.default_rng(7)
    for step in range(8):
        dec = brake.on_step(step, float(1.0 + 0.005 * rng.normal()), reward_proxy=0.2, d_kl=1.0)
    assert dec.action == "CONTINUE"
    bw, j_nn = SLTTrainingBrake(cfg), np.array([[0.0, 2.0], [0.0, 0.0]])
    j3 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    for i, lv in enumerate([0.50, 0.51, 0.50, 0.52, 0.50]):
        bw.on_step(i, lv, reward_proxy=2.0, d_kl=0.5, beta_kl_current=0.5)
    d_inc = bw.on_step(5, 1.50, reward_proxy=2.0, d_kl=0.5, beta_kl_current=0.5, jac_2x2=j_nn)
    assert d_inc.action == "INCREASE_KL_BETA" and d_inc.recommended_beta_kl > d_inc.beta_kl_crit
    d_h = bw.on_step(6, 1.52, 2.0, 0.5, d_inc.recommended_beta_kl, jac_2x2=j_nn, jac_3x3=j3)
    assert d_h.action == "HALT_PHASE_TRANSITION"
    assert json.loads(json.dumps(d_h.to_dict()))["action"] == "HALT_PHASE_TRANSITION"
    torch.manual_seed(0)
    layer = torch.nn.Linear(4, 2)
    opt, pt_b, last = torch.optim.SGD(layer.parameters(), lr=0.05), SLTTrainingBrake(), None
    for step in range(7):
        opt.zero_grad()
        loss = (layer(torch.ones(4, 4)) - 1.0).square().mean()
        loss.backward()
        last = pt_b.on_pytorch_step(step, loss, layer.parameters(), torch.tensor(0.5), 0.4, 0.1)
        opt.step()
    assert last is not None and last.action in {"CONTINUE", "INCREASE_KL_BETA", "HALT_PHASE_TRANSITION"}
