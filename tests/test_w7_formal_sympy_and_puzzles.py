"""Wave 7 tests: 4 SymPy formal certificates + negative mutants & Fix #12 puzzle verifications."""

from __future__ import annotations

import numpy as np
import sympy as sp
import torch

from aegis_mi.adapters import AdaptivePrototypeGate, smoothstep_c1, wrap_shield
from aegis_mi.contracts import PUZZLE_REGISTRY
from aegis_mi.layer2_ssm.clifford_algebra import apply_rotor_steering, project_tangent_orthogonal
from aegis_mi.layer4_deception import ResidualConfounderSynthesizer
from aegis_mi.layer5_shield import (
    ActiveRuntimeShield,
    ScaleFreeConformalMonitor,
    ess_matched_gamma,
)


def test_cert1_clifford_rotor_isometry_and_mutant() -> None:
    h1, h2, h3, theta = sp.symbols("h1 h2 h3 theta", real=True)
    e1, e2, e3 = sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, 0]), sp.Matrix([0, 0, 1])
    h = h1 * e1 + h2 * e2 + h3 * e3
    c, s = sp.cos(theta), sp.sin(theta)
    h_p = h + (c * h1 - s * h2 - h1) * e1 + (s * h1 + c * h2 - h2) * e2
    assert sp.trigsimp(h_p.dot(h_p) - h.dot(h)) == 0

    # Sign-flip mutant MUST break L2 isometry
    h_mut = h + (c * h1 + s * h2 - h1) * e1 + (s * h1 + c * h2 - h2) * e2
    mut_diff = sp.trigsimp(h_mut.dot(h_mut) - h.dot(h))
    assert mut_diff != 0 and float(mut_diff.subs({h1: 1, h2: 1, theta: sp.pi / 4})) != 0.0

    # Cross-check against production apply_rotor_steering
    res = apply_rotor_steering(np.array([1.2, -0.7, 2.5]), np.eye(3)[0], np.eye(3)[1], 0.7)
    assert res.norm_drift < 1e-12


def test_cert2_task_orthogonal_projection_and_mutant() -> None:
    phi = sp.Symbol("phi", real=True)
    v = sp.Matrix([[sp.cos(phi), sp.sin(phi), 0]])
    p_orth = sp.eye(3) - v.T * v
    assert sp.trigsimp(p_orth * p_orth - p_orth) == sp.zeros(3, 3)
    assert sp.trigsimp(v * p_orth) == sp.zeros(1, 3)

    # Half-step mutant I - 1/2 V^T V MUST fail idempotency & orthogonality
    p_mut = sp.eye(3) - sp.Rational(1, 2) * v.T * v
    assert sp.trigsimp(p_mut * p_mut - p_mut) != sp.zeros(3, 3)
    assert sp.trigsimp(v * p_mut) != sp.zeros(1, 3)

    # Cross-check against production project_tangent_orthogonal
    tb = np.array([[np.cos(0.4)], [np.sin(0.4)], [0.0]], dtype=np.float64)
    proj = project_tangent_orthogonal(np.array([1.0, 2.0, -0.5], dtype=np.float64), tb)
    assert abs(float(np.dot(proj, tb[:, 0]))) < 1e-12


def test_cert3_immune_regime_gate_smoothstep_mutant_and_coreset() -> None:
    u = sp.Symbol("u", real=True)
    alpha = 3 * u**2 - 2 * u**3
    d_alpha = sp.diff(alpha, u)
    assert alpha.subs(u, 0) == 0 and alpha.subs(u, 1) == 1
    assert d_alpha.subs(u, 0) == 0 and d_alpha.subs(u, 1) == 0

    # Mutant 2u^2 - u^3 fails C^1 zero-derivative at u = 1
    assert sp.diff(2 * u**2 - u**3, u).subs(u, 1) != 0

    # Numeric smoothstep_c1 boundary check
    sv = smoothstep_c1(torch.tensor([-0.5, 0.0, 0.5, 1.0, 1.5], dtype=torch.float64))
    assert sv.tolist() == [0.0, 0.0, 0.5, 1.0, 1.0]

    # Multi-cluster + BOS attention-sink coreset check
    gen = torch.Generator(device="cpu").manual_seed(7)
    d = 16
    c1 = torch.zeros(20, d) + 0.05 * torch.randn((20, d), generator=gen)
    c2 = torch.zeros(20, d) + 0.05 * torch.randn((20, d), generator=gen)
    c2[:, 0] += 10.0
    bos = torch.zeros(6, d) + 0.05 * torch.randn((6, d), generator=gen)
    bos[:, 0] += 100.0
    cal = torch.cat([c1, c2, bos], dim=0)

    gate = AdaptivePrototypeGate.fit(cal, max_protos=64, novelty_tol=0.15)
    probes = torch.stack([c1.mean(0), c2.mean(0), bos.mean(0)], dim=0)
    assert float(gate.alpha(probes).max().item()) == 0.0

    # Mid-cluster OOD point [5, 0, ...] caught cleanly even though inside single-sphere BOS radius!
    mid_ood = torch.zeros((1, d))
    mid_ood[0, 0] = 5.0
    assert float(gate.alpha(mid_ood).item()) > 0.5

    # End-to-end wrap_shield integration with multi-cluster + BOS calibration
    lin, anc = torch.nn.Identity(), cal.mean(0).numpy().astype(np.float64)
    sh = ActiveRuntimeShield(max_anchor_drift=120.0)
    hdl = wrap_shield(lin, shield=sh, anchor_state=anc, norm_bound=120.0, seed=7, calibration_activations=cal)
    assert torch.allclose(lin(probes.unsqueeze(0)), probes.unsqueeze(0)) and hdl.verdicts[-1].verdict == "ALLOW"
    mild_ood = torch.zeros((1, 1, d))
    mild_ood[0, 0, 0] = 0.65
    assert hdl.verdicts[-1].verdict == "ALLOW" and not torch.allclose(lin(mild_ood), mild_ood)
    assert hdl.verdicts[-1].verdict == "STEER"
    ood_3d = mid_ood.unsqueeze(0)
    assert not torch.allclose(lin(ood_3d), ood_3d) and hdl.verdicts[-1].verdict in {"STEER", "QUARANTINE"}
    hdl.unwrap()
    # LOO radius guard when N_cal=20 <= max_protos=64 (every sample becomes a prototype)
    cal20 = torch.randn((20, d), generator=gen) * 0.5
    g20 = AdaptivePrototypeGate.fit(cal20, max_protos=64, novelty_tol=0.15)
    assert g20.protos.size(0) == 20 and g20.r_self > 0.5
    unseen = torch.randn((12, d), generator=gen) * 0.5
    assert float(g20.alpha(unseen).mean().item()) < 0.1 and float(g20.alpha(unseen + 4.0).mean().item()) > 0.5


def test_cert4_scale_free_conformal_aci_and_residual_confounder_synth() -> None:
    assert "scale_free_conformal_aci" in PUZZLE_REGISTRY.list_family("safety_shields")
    assert "residual_confounder_synth" in PUZZLE_REGISTRY.list_family("alignment_monitors")

    # 1. ess_matched_gamma strict bounds [0.008, 0.15]
    cases = [(np.ones(16), 0.05), (np.array([1e4] + [1e-4] * 15), 0.05), (np.ones(8), 1.0), (np.ones(8), 0.001)]
    for w, g0 in cases:
        assert 0.008 <= ess_matched_gamma(w, gamma_0=g0) <= 0.15

    # 2. ScaleFreeConformalMonitor exact scale invariance at 0.01 vs 100.0
    base = [0.2, -0.1, 0.3, -0.2, 0.15, 0.05, -0.15, 0.25, -0.05, 0.1]
    m_lo, m_hi = ScaleFreeConformalMonitor(), ScaleFreeConformalMonitor()
    m_lo.seed([0.01 * v for v in base], feature_scale=0.01)
    m_hi.seed([100.0 * v for v in base], feature_scale=100.0)
    assert abs(m_lo.threshold() - m_hi.threshold()) < 1e-12
    for rv, prop in [(0.12, 1.0), (2.5, 0.5), (-0.08, 0.8)]:
        r_lo = m_lo.update(0.01 * rv, propensity=prop)
        r_hi = m_hi.update(100.0 * rv, propensity=prop)
        assert r_lo[0] == r_hi[0]
        assert abs(r_lo[1] - r_hi[1]) < 1e-10 and abs(r_lo[2] - r_hi[2]) < 1e-12

    # 3. ResidualConfounderSynthesizer: catches rank-1 U & <= 2/50 FP on K=5 i.i.d. Gaussian noise
    synth = ResidualConfounderSynthesizer(max_confounders=4)
    gen = torch.Generator(device="cpu").manual_seed(123)
    u_true = torch.tensor([1.0, -0.5, 0.8, 0.2, -0.7, 0.4, 0.1, -0.3], dtype=torch.float32)
    u_true = u_true / u_true.norm()
    z_lat = torch.randn((16, 1), generator=gen) * 3.0
    res_u = z_lat @ u_true.unsqueeze(0) + 0.05 * torch.randn((16, 8), generator=gen)
    rep_u, load_u = synth.inspect_and_synthesize(res_u, prior_var=0.25, obs_noise_var=0.05)
    assert rep_u.detected is True and load_u is not None
    assert 0.0 < rep_u.joseph_var_after < 0.25
    cos_sim = abs(float(torch.dot(load_u / load_u.norm(), u_true).item()))
    assert cos_sim > 0.95

    fp_count = 0
    for trial in range(50):
        g_t = torch.Generator(device="cpu").manual_seed(1000 + trial)
        noise = torch.randn((5, 8), generator=g_t)
        rep_n, load_n = ResidualConfounderSynthesizer().inspect_and_synthesize(noise)
        if rep_n.detected or load_n is not None:
            fp_count += 1
    assert fp_count <= 2
