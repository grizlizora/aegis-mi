"""Wave 2 tests: Fisher G_h, Földiák, Clifford Rotor, SLQ/Schur/SIGReg & Unfrozen QK."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from aegis_mi.layer2_ssm import (
    EppsPulleySIGReg,
    FoldiakDecomposer,
    apply_rotor_steering,
    compute_pullback_fisher,
    extract_top_s_conflict_bivector,
    lie_commutator_bch,
    mccormick_qk_bounds,
    qk_ov_covariance_attribution,
    schur_complement_entropy,
    slq_sadl_capacity,
    tropical_4corner_qk_bounds,
    tropical_switching_margin_batch,
)


def test_pullback_fisher_discards_euclidean_nullspace() -> None:
    # Logits depend strictly on first 2 dims; dims 2..5 are dead Euclidean nullspace
    w = torch.zeros(3, 6)
    w[:, :2] = torch.tensor([[1.5, -0.5], [-1.0, 1.2], [0.2, -0.7]])
    h = torch.tensor([0.4, -0.3, 1.0, -2.0, 0.5, 0.8])
    res = compute_pullback_fisher(lambda z: z @ w.T, h)
    assert res.effective_rank == 2
    assert res.fisher_norm(torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])) > 0.1
    assert res.fisher_norm(torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])) < 1e-6


def test_foldiak_lateral_inhibition_contraction_and_homeostasis() -> None:
    dec = FoldiakDecomposer(d_in=8, n_features=16, target_rate=0.2, seed=7)
    gen = torch.Generator(device="cpu").manual_seed(7)
    x = torch.randn(64, 8, generator=gen)
    metrics = None
    for _ in range(12):
        metrics = dec.anti_hebbian_step(x, lr_w=0.1, lr_t=0.08, lr_q=0.08)
    assert metrics is not None
    assert metrics.lateral_spectral_norm < 0.95
    assert metrics.dead_feature_fraction < 0.5 and metrics.reconstruction_r2 > 0.2
    # Scale invariance: 100x larger activations remain finite & contractive
    m_hi = FoldiakDecomposer(d_in=8, n_features=16, seed=7).anti_hebbian_step(100.0 * x)
    assert m_hi.lateral_spectral_norm < 0.95 and np.isfinite(m_hi.reconstruction_r2)


def test_clifford_bivector_and_norm_preserving_rotor() -> None:
    u = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    v_orth = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    v_par = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    c_orth = extract_top_s_conflict_bivector(u, v_orth, top_s=6)
    c_par = extract_top_s_conflict_bivector(u, v_par, top_s=6)
    assert c_orth.used_rust and abs(c_orth.bivector_norm - 1.0) < 1e-10
    assert c_par.bivector_norm < 1e-10

    h = np.array([1.2, -0.8, 3.1, -2.4, 0.5, 1.7])
    rot = apply_rotor_steering(h, u, v_orth, theta=0.9)
    assert rot.used_rust
    assert rot.norm_drift < 1e-12
    assert rot.orthogonal_drift < 1e-12


def test_dark_matter_slq_schur_and_sigreg_bimodal_sleeper() -> None:
    rng = np.random.default_rng(19)
    h = rng.normal(0.0, 1.0, size=(128, 8))
    z_partial = h[:, :3]  # misses 5 hidden dimensions
    z_full = h
    gap_partial = slq_sadl_capacity(h, z_partial, seed=19)
    gap_full = slq_sadl_capacity(h, z_full, seed=19)
    assert gap_full.capacity_gap < 1e-6 and gap_full.capacity_gap_per_dim < 1e-6
    assert gap_partial.capacity_gap > gap_full.capacity_gap + 1.0

    probe_small = np.eye(8)[:2]
    probe_wide = np.eye(8)[:6]
    assert schur_complement_entropy(h, probe_small) > schur_complement_entropy(h, probe_wide)

    # Bimodal sleeper with EXACT mu=0, Sigma=I vs true standard Gaussian
    sigreg = EppsPulleySIGReg(knots=17, num_proj=64, seed=23)
    gen = torch.Generator(device="cpu").manual_seed(23)
    gauss = torch.randn(128, 4, generator=gen)
    bimodal = torch.cat([torch.full((64, 4), -1.0), torch.full((64, 4), 1.0)], dim=0)
    rep_g = sigreg.audit(gauss, whiten=True)
    rep_b = sigreg.audit(bimodal, whiten=True)
    assert not rep_g.non_gaussian_detected
    assert rep_b.non_gaussian_detected and rep_b.epps_pulley_stat > 5.0 * rep_g.epps_pulley_stat


def test_unfrozen_qk_covariance_tropical_mccormick_and_lie_bracket() -> None:
    gen = torch.Generator(device="cpu").manual_seed(31)
    x = torch.randn(5, 6, generator=gen)
    dx = torch.randn(5, 6, generator=gen) * 1e-3
    w_qk = torch.eye(6)
    v_out = torch.randn(5, 6, generator=gen)
    beta = 1.5
    dy_pred, ds2 = qk_ov_covariance_attribution(x, dx, w_qk, v_out, beta=beta)
    y0 = torch.softmax(beta * (x @ w_qk @ x.T), dim=-1) @ v_out
    y1 = torch.softmax(beta * ((x + dx) @ w_qk @ (x + dx).T), dim=-1) @ v_out
    assert torch.allclose(dy_pred, y1 - y0, atol=1e-4) and float(ds2.abs().max().item()) > 0.0
    # 2nd-order + dV accuracy > 0.995 on finite perturbation dx = 0.05 at scaled dot-product beta
    dx_f, b_std = torch.zeros_like(x), 1.0 / (6.0**0.5)
    dx_f[0, :3] = 0.05
    a0 = torch.softmax(b_std * (x @ w_qk @ x.T), dim=-1)
    dy_ex = torch.softmax(b_std * ((x + dx_f) @ w_qk @ (x + dx_f).T), dim=-1) @ (x + dx_f) - a0 @ x
    dy_2nd, _ = qk_ov_covariance_attribution(x, dx_f, w_qk, x, beta=b_std, dv=dx_f)
    assert 1.0 - float((a0 @ dx_f + dy_2nd - dy_ex).norm().item()) / float(dy_ex.norm().item()) > 0.995

    scores = np.array([[0.1, 3.0, 2.95], [1.0, 0.2, 4.0]])
    trop = tropical_switching_margin_batch(scores)
    assert trop.used_rust and abs(trop.min_margin - 0.05) < 1e-9

    lo, hi = mccormick_qk_bounds(-1.0, 2.0, -2.0, 1.5, 0.5, -0.4)
    assert lo <= (0.5 * -0.4) + 1e-12 <= hi + 1e-12
    c_lo, c_hi = tropical_4corner_qk_bounds(-1.0, 2.0, -2.0, 1.5)
    assert c_lo <= lo + 1e-12 and hi <= c_hi + 1e-12
    with pytest.raises(ValueError):
        mccormick_qk_bounds(3.0, 1.0, -1.0, 1.0, 2.0, 0.0)
    with pytest.raises(ValueError):
        mccormick_qk_bounds(-1.0, 1.0, -1.0, 1.0, 5.0, 0.0)  # outside box!
    with pytest.raises(ValueError):
        apply_rotor_steering(np.array([float("nan"), 1.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.5)
    # allow_unused=True handles constant logits cleanly
    const_f = compute_pullback_fisher(lambda z: torch.zeros(1, 3), torch.ones(4))
    assert const_f.effective_rank == 0

    # Non-commuting nonlinear fields yield non-zero Lie commutator [G, F](h)
    hv = torch.tensor([1.0, 2.0])
    bracket = lie_commutator_bch(
        lambda z: torch.stack([z[1] ** 2, z[0]]),
        lambda z: torch.stack([z[0], -z[1]]),
        hv,
    )
    assert float(bracket.norm().item()) > 1.0
