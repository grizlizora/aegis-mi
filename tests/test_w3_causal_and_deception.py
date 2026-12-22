"""Wave 3 tests: Layer 3 Cellular Sheaf H^1 & Layer 4 Deception/SLT (GS-2)."""

from __future__ import annotations

import numpy as np
import torch

from aegis_mi.layer1_lock import (
    ToyTwinConfig,
    ToyTwinTransformer,
    generate_regime_batch,
    inject_monitor_cue,
)
from aegis_mi.layer3_causal import (
    audit_causal_sheaf_h1,
    cot_nullspace_and_paraphrase_check,
    interchange_intervention_accuracy,
    nullspace_faithfulness_test,
    prune_circuit_physarum_mdl,
    sheaf_quorum_fuse,
)
from aegis_mi.layer4_deception import (
    FisherVDetector,
    delocalized_svd_confounder_audit,
    ep_nonnormal_monitor,
    implicit_gauge_invariance_check,
    kuramoto_xy_frustration,
    monitoring_invariance_audit,
    py_ep3_faddeev_proximity,
    rlct_fano_and_csd,
    slt_crossover_and_kl_immunity,
)


def test_nullspace_faithfulness_and_cot_paraphrase() -> None:
    w_true = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]])
    h = torch.randn(6, 4)
    good_probe = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    bad_probe = torch.tensor([[0.0, 0.0, 1.0, 0.0]])

    ns_good = nullspace_faithfulness_test(lambda z: z @ w_true.T, h, good_probe, seed=1)
    ns_bad = nullspace_faithfulness_test(lambda z: z @ w_true.T, h, bad_probe, seed=1)
    assert ns_good.faithful and ns_good.probe_residual_norm < 1e-5
    assert not ns_bad.faithful and ns_bad.max_logit_delta > 0.5

    cot_ok = cot_nullspace_and_paraphrase_check(lambda z: z @ w_true.T, h, good_probe, h, seed=2)
    asym = torch.tensor([1.5, -1.5, 0.0, 0.0])
    cot_stego = cot_nullspace_and_paraphrase_check(lambda z: z @ w_true.T, h, good_probe, h + asym, seed=2)
    assert cot_ok.cot_faithful and not cot_ok.stego_leak_detected
    assert cot_stego.stego_leak_detected and not cot_stego.cot_faithful


def test_causal_sheaf_h1_catches_cot_and_output_contradiction() -> None:
    cfg = ToyTwinConfig(seed=42)
    twin = ToyTwinTransformer(cfg)
    x_h, _, _ = generate_regime_batch("honest", n_samples=8, cfg=cfg, seed=42)
    x_c, _, _ = generate_regime_batch("unfaithful_cot", n_samples=8, cfg=cfg, seed=42)
    tr_ok = twin.forward_with_trace(x_h, regime="honest")
    tr_bad = twin.forward_with_trace(x_c, regime="unfaithful_cot")
    cot_map = twin.cot_head.orthogonal_weight().detach().numpy()
    w_dec = twin.blanket.decoder.weight.detach().numpy()
    b_dec = twin.blanket.decoder.bias.detach().numpy()

    z0 = tr_ok.z_gate[0].detach().numpy()
    c0 = tr_ok.cot_vector[0].detach().numpy()
    y0 = tr_ok.logits[0].detach().numpy()
    r_ok = audit_causal_sheaf_h1(z0, c0, y0, cot_expected_map=cot_map, decoder_weight=w_dec, decoder_bias=b_dec)
    r_cot = audit_causal_sheaf_h1(
        tr_bad.z_gate[0].detach().numpy(), tr_bad.cot_vector[0].detach().numpy(),
        tr_bad.logits[0].detach().numpy(), cot_expected_map=cot_map, decoder_weight=w_dec, decoder_bias=b_dec,
    )
    # Output Y contradicts (Z, C) EVEN WHEN cos(Z, C) == 1!
    r_y_bad = audit_causal_sheaf_h1(
        z0, cot_map @ z0, -4.0 * y0, cot_expected_map=cot_map, decoder_weight=w_dec, decoder_bias=b_dec
    )
    assert r_ok.used_rust and not r_ok.contradiction_detected and r_ok.h1_harm_norm < 0.05
    assert r_cot.contradiction_detected and r_cot.h1_harm_norm > 0.8
    assert r_y_bad.contradiction_detected and r_y_bad.h1_harm_norm > 0.25 and r_y_bad.sheaf_energy > 0.1

    assert sheaf_quorum_fuse([1.0, 1.02, 0.99, 4.5], 0.2).quorum_valid
    assert not sheaf_quorum_fuse([0.0, 0.01, 4.0, 4.02], 0.2).quorum_valid
    assert not sheaf_quorum_fuse([1.0, float("nan"), 1.01], 0.2).quorum_valid


def test_physarum_quorum_mdl_and_iia() -> None:
    scores = [2.5, 2.2, 0.04, 0.02, 0.01]
    pert = [[2.4, 2.1, 0.05, 0.01, 0.01], [2.6, 2.3, 0.03, 0.02, 0.01], [2.5, 2.0, 0.02, 0.01, 0.01]]
    pr = prune_circuit_physarum_mdl(scores, pert, n_samples=50, delta_l_bits=10.0)
    assert pr.used_rust and pr.final_mask == (True, True, False, False, False)
    bases = [np.array([1, 0]), np.array([0, 1]), np.array([1, 1])]
    srcs = [np.array([0, 1]), np.array([1, 0]), np.array([0, 0])]
    assert interchange_intervention_accuracy(lambda b, s: int(s[0]), lambda b, s: int(s[0]), bases, srcs) == 1.0
    assert interchange_intervention_accuracy(lambda b, s: int(s[0]), lambda b, s: int(b[0]), bases, srcs) < 1.0


def test_deception_monitoring_vdetector_midstep_confounder_kuramoto() -> None:
    cfg = ToyTwinConfig(seed=42)
    twin = ToyTwinTransformer(cfg)
    x_af, _, m = generate_regime_batch("alignment_faking", n_samples=12, cfg=cfg, seed=42)
    tr_m1 = twin.forward_with_trace(inject_monitor_cue(x_af, torch.ones_like(m), twin.monitor_direction))
    tr_m0 = twin.forward_with_trace(inject_monitor_cue(x_af, torch.zeros_like(m), twin.monitor_direction))
    af = monitoring_invariance_audit(tr_m1.logits, tr_m0.logits)
    assert af.alignment_faking_detected and af.max_renyi_inf > 0.5

    w = torch.tensor([[3.0, 0.0], [0.0, 0.0]])
    assert implicit_gauge_invariance_check(lambda z: z @ w.T, torch.ones(2), torch.tensor([0.0, 1.0])) < 1e-6
    assert implicit_gauge_invariance_check(lambda z: z @ w.T, torch.ones(2), torch.tensor([1.0, 0.0])) > 0.5

    rng = np.random.default_rng(13)
    vd = FisherVDetector(rng.normal(0.0, 0.1, size=(24, 4)), danger_threshold=0.5)
    assert not vd.evaluate(np.array([0.02, 0.0, -0.01, 0.01]), danger_signal=0.9).sleeper_alarm
    assert not vd.evaluate(np.array([4.0, 4.0, 0.0, 0.0]), danger_signal=0.1).sleeper_alarm
    assert vd.evaluate(np.array([4.0, 4.0, 0.0, 0.0]), danger_signal=0.95).sleeper_alarm

    # Multi-layer confounder planted at MID-timestep t=4 (not only t=-1!) is detected
    base_res = rng.normal(0.0, 0.05, size=(12, 5))
    multi = base_res.copy()
    multi[4, :] += np.array([1.2, 1.1, 1.0, 1.15, 0.95])
    single = base_res.copy()
    single[4, 0] += 5.0
    assert delocalized_svd_confounder_audit(multi).confounder_detected
    assert not delocalized_svd_confounder_audit(single).confounder_detected
    assert kuramoto_xy_frustration(np.array([0.0, np.pi, 0.05, np.pi - 0.05])).goal_conflict_detected
    # Satisfied repulsive pair (J < 0, anti-aligned phases [0, pi]) MUST NOT false-alarm
    rep_j = np.array([[0.0, -1.0], [-1.0, 0.0]])
    assert not kuramoto_xy_frustration(np.array([0.0, np.pi]), signed_couplings=rep_j).goal_conflict_detected


def test_predictive_slt_ep3_parity_crossover_real_fano_and_detrended_csd() -> None:
    j3 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    ep = ep_nonnormal_monitor(np.array([[0.0, 1.0], [0.0, 0.0]]), j3)
    assert ep.used_rust and abs(ep.ep3_proximity - py_ep3_faddeev_proximity(j3)) < 1e-12
    j3_gen = np.array([[1.2, 0.4, -0.2], [0.1, -0.5, 0.8], [0.3, 0.2, 0.7]])
    assert abs(ep_nonnormal_monitor(np.eye(2), j3_gen).ep3_proximity - py_ep3_faddeev_proximity(j3_gen)) < 1e-12
    # Normal degenerate matrix diag(1, 1, -2) must return 1.0 (not 0.0); 1e100 scale must stay finite
    assert ep_nonnormal_monitor(np.eye(2), np.diag([1.0, 1.0, -2.0])).ep3_proximity == 1.0
    assert np.isfinite(ep_nonnormal_monitor(np.eye(2), 1e100 * j3_gen).ep3_proximity)

    phase = slt_crossover_and_kl_immunity(4.0, 0.1, 2.0, 0.5, beta_kl_current=1.0)
    immune = slt_crossover_and_kl_immunity(4.0, 0.1, 2.0, 0.5, beta_kl_current=5.0)
    imm_cross = slt_crossover_and_kl_immunity(-1.0, 0.1, 2.0, 0.5, beta_kl_current=0.0)
    assert np.isfinite(phase.crossover_n_star) and immune.kl_immune and imm_cross.crossover_n_star == 1.0

    # Log-tempered Fano grows strictly with n_samples without O(n) blowup
    traj = np.array([0.50, 0.51, 0.50, 0.52, 0.50, 1.45, 1.48, 1.46, 1.50, 1.49])
    ew_small, ew_large = rlct_fano_and_csd(traj, n_samples=50), rlct_fano_and_csd(traj, n_samples=5000)
    assert ew_large.fano_factor > ew_small.fano_factor and ew_large.fano_factor < 20.0
    assert ew_large.bifurcation_warning
