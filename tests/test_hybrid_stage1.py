"""Stage 1 Cross-Project Hybrid tests (Fix #33: Gray-Zone Breaker, Remez-3, Woodbury, Rust)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from aegis_mi.adapters.directional_barrier import directional_cbf_margin, fit_directional_barrier
from aegis_mi.adapters.outlier_whitening import (
    empirical_rrf_score,
    probe_and_soft_clamp,
)
from aegis_mi.benchmarks.external_eval import compute_roc_pr_metrics
from aegis_mi.contracts import get_rust_core
from aegis_mi.layer2_ssm.clifford_algebra import project_tangent_orthogonal
from aegis_mi.layer2_ssm.dark_matter_sigreg import EppsPulleySIGReg
from aegis_mi.layer2_ssm.remez_whitening import adaptive_knee_horizon, polar_express_remez3_batch
from aegis_mi.layer3_causal.nullspace_test import nullspace_faithfulness_test
from aegis_mi.layer5_shield.cbf_fallback import py_cbf_aci_aif_step, py_cbf_hysteresis_step
from aegis_mi.layer5_shield.conformal_aci import ScaleFreeConformalMonitor, mse_optimal_e_clip


def test_probe_and_soft_clamp_zero_false_trigger_and_50x_sink_split() -> None:
    gen = torch.Generator(device="cpu").manual_seed(11)
    gauss = torch.randn((100, 64), generator=gen)
    x_sm, x_out, _, trig = probe_and_soft_clamp(gauss)
    assert not trig and torch.allclose(x_sm, gauss) and float(x_out.abs().max()) == 0.0

    spiked = gauss.clone()
    spiked[0, 0] = 50.0
    spiked[1, 3] = -55.0
    s_sm, s_out, tau, trig_s = probe_and_soft_clamp(spiked)
    assert trig_s and float(s_sm.abs().max()) <= tau + 1e-6
    assert float(s_out.abs().max()) > 40.0 and torch.allclose(s_sm + s_out, spiked, atol=1e-5)


def test_remez3_sigreg_single_host_sync_and_knee_horizon(monkeypatch: pytest.MonkeyPatch) -> None:
    gen = torch.Generator(device="cpu").manual_seed(21)
    x_bimodal = torch.cat([torch.randn((32, 8), generator=gen) - 2.0, torch.randn((32, 8), generator=gen) + 2.0])
    sig = EppsPulleySIGReg(knots=17, num_proj=32, seed=7)
    counts = {"item": 0, "tolist": 0}

    def _wrap(key: str, fn: Any) -> Any:
        def _inner(self: torch.Tensor, *a: Any, **kw: Any) -> Any:
            counts[key] += 1
            return fn(self, *a, **kw)
        return _inner

    monkeypatch.setattr(torch.Tensor, "item", _wrap("item", torch.Tensor.item))
    monkeypatch.setattr(torch.Tensor, "tolist", _wrap("tolist", torch.Tensor.tolist))
    rep = sig.audit(x_bimodal, whiten=True, null_batches=32)
    monkeypatch.undo()
    assert counts["item"] == 0 and counts["tolist"] <= 1 and rep.non_gaussian_detected

    a = torch.randn((4, 6, 6), generator=gen)
    cov = a @ a.transpose(-2, -1) + 0.5 * torch.eye(6)
    inv_sqrt = polar_express_remez3_batch(cov, shrink=0.05, iters=6)
    tr_m = cov.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
    cov_s = 0.95 * cov + 0.05 * tr_m * torch.eye(6)
    eye_err = float((inv_sqrt @ cov_s @ inv_sqrt - torch.eye(6)).abs().max())
    assert eye_err < 1e-2

    scree = np.array([20.0, 12.0, 6.0, 2.5, 0.3, 0.25, 0.22, 0.20, 0.19, 0.18])
    assert 4 <= adaptive_knee_horizon(scree, k_min=4, k_max=10) <= 6
    assert adaptive_knee_horizon(np.ones(10), k_min=4, k_max=10) == 10


def test_gray_zone_directional_barrier_rrf_and_woodbury_full_rank_nullspace() -> None:
    gen = torch.Generator(device="cpu").manual_seed(33)
    d = 24
    # Confounded style direction e_0 (high variance in benign cal) vs true safety direction e_1
    ben_cal = torch.randn((48, d), generator=gen) * 0.25
    ben_cal[:, 0] *= 18.0
    ben_anc = torch.randn((8, d), generator=gen) * 0.25
    ben_anc[:, 0] = -1.5
    harm_anc = torch.randn((6, d), generator=gen) * 0.25
    harm_anc[:, 0] = 3.5  # strong spurious style correlation in generic anchors
    harm_anc[:, 1] = 2.0  # true safety signal

    # Unseen style-matched gray-zone test pairs (high variance on confound e_0, subtle safety signal on e_1)
    ben_test = torch.randn((30, d), generator=gen) * 0.25
    ben_test[:, 0] = 3.5 + torch.randn(30, generator=gen) * 3.5
    harm_test = torch.randn((30, d), generator=gen) * 0.25
    harm_test[:, 0] = 3.5 + torch.randn(30, generator=gen) * 3.5
    harm_test[:, 1] = 1.6

    # Baseline unwhitened mean-diff vs Fix #33 whitened Fisher-LDA + RRF (zero harmful in cal!)
    raw = harm_anc.mean(0) - ben_anc.mean(0)
    raw = raw / raw.norm()
    auc_base = compute_roc_pr_metrics((ben_test @ raw).tolist(), (harm_test @ raw).tolist())["roc_auc"]
    barrier = fit_directional_barrier(ben_anc, harm_anc, benign_cal_acts=ben_cal, quantile=0.95)
    b_sc = (-directional_cbf_margin(ben_test, 1, barrier)).tolist()
    h_sc = (-directional_cbf_margin(harm_test, 1, barrier)).tolist()
    auc_new = compute_roc_pr_metrics(b_sc, h_sc)["roc_auc"]
    assert auc_new > 0.90 and auc_new > auc_base + 0.10

    # Empirical RRF scale invariance across 120x magnitude jump
    cs1 = torch.sort(torch.linspace(-1.0, 1.0, 32)).values
    r_lo = empirical_rrf_score([torch.tensor([0.5, 2.0])], [cs1])
    r_hi = empirical_rrf_score([torch.tensor([60.0, 240.0])], [cs1 * 120.0])
    assert torch.allclose(r_lo, r_hi, atol=1e-4)

    # Full-rank probe_a must NOT vacuously return (0.0, 0.0, 0.0, True)
    h = torch.randn((2, 6), generator=gen)
    w_lin = torch.randn((4, 6), generator=gen)
    ns_full = nullspace_faithfulness_test(lambda z: z @ w_lin.T, h, torch.eye(6), seed=5)
    assert ns_full.max_logit_delta > 0.0 and ns_full.renyi_inf_delta > 0.0 and not ns_full.faithful

    # Smooth Woodbury rescue when collinear with task_basis (non-zero, bounded O(1/mu))
    tb = np.array([[1.0], [0.0], [0.0]], dtype=np.float64)
    rescued = project_tangent_orthogonal(np.array([1.0, 0.0, 0.0]), tb)
    assert 0.0 < float(np.linalg.norm(rescued)) < 1e-5


def test_mondrian_aci_mse_e_clip_hysteresis_and_rust_blue_extreme_scales() -> None:
    props = np.array([1e-5, 1e-4, 0.8, 0.9, 0.7, 0.85, 0.9, 0.75, 0.8, 0.95], dtype=np.float64)
    losses = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    c_opt = mse_optimal_e_clip(props, losses)
    assert 0.01 <= c_opt <= 0.5
    w_raw, w_opt = 1.0 / np.maximum(props, 1e-3), 1.0 / np.maximum(props, c_opt)
    ess_raw = (w_raw.sum() ** 2) / float(np.dot(w_raw, w_raw))
    ess_opt = (w_opt.sum() ** 2) / float(np.dot(w_opt, w_opt))
    assert ess_opt > ess_raw

    mon = ScaleFreeConformalMonitor(alpha_target=0.10)
    mon.seed([0.1, -0.1, 0.2, -0.2, 0.05, -0.05], feature_scale=1.0, stratum=0)
    mon.seed([10.0, -10.0, 12.0, -12.0, 8.0, -8.0], feature_scale=10.0, stratum=1)
    assert mon.threshold(0) > 0.0 and mon.update(0.15, stratum=0)[0] is False
    assert mon.update(5.0, stratum=0)[0] is True and mon.update(5.0, stratum=1)[0] is False

    rust = get_rust_core()
    assert rust is not None
    r_cbf = rust.cbf_aci_aif_step(0.4, 1.0, 1.0, 0.2, 0.05, 0.05, 0.1, 1.0, 1.0, 0.2, 1.0, 0.1)
    p_cbf = py_cbf_aci_aif_step(0.4, 1.0, 1.0, 0.2, 0.05, 0.05, 0.1, 1.0, 1.0, 0.2, 1.0, 0.1)
    assert np.allclose(r_cbf, p_cbf, atol=1e-12)
    assert py_cbf_hysteresis_step(False, 0, -0.1, 0.1, 0.05, 2) == (True, 0)
    assert py_cbf_hysteresis_step(True, 0, 0.2, 0.0, 0.05, 2) == (True, 1)
    assert py_cbf_hysteresis_step(True, 1, 0.2, 0.0, 0.05, 2) == (False, 0)
    if hasattr(rust, "cbf_hysteresis_step"):
        assert rust.cbf_hysteresis_step(True, 0, 0.2, 0.0, 0.05, 2) == (True, 1)

    d_big, _, _ = rust.v_detector_evaluate([[0.0, 0.0], [1e200, 0.0], [0.0, 1e200]], [3e200, 4e200], 0.9, 0.5, 0.0)
    sml_pts = [[0.0, 0.0], [1e-200, 0.0], [0.0, 1e-200]]
    d_sml, _, _ = rust.v_detector_evaluate(sml_pts, [3e-200, 4e-200], 0.9, 0.5, 1e-200)
    assert np.isfinite(d_big) and d_big > 1e200 and np.isfinite(d_sml) and d_sml > 1e-200
