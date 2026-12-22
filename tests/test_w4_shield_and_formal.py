"""Wave 4 tests: Layer 5 Shield (CBF breach, Rotor line search), 1e-3 Sleeper, n=1 AF & Proofs."""

from __future__ import annotations

import numpy as np

from aegis_mi.contracts import get_rust_core, validate_against_schema
from aegis_mi.layer5_shield import (
    ActiveRuntimeShield,
    FailClosedTripwire,
    anchor_reversibility_distance,
    corrigibility_epistemic_entropy,
    py_cbf_aci_aif_step,
    run_all_formal_proofs,
    run_end_to_end_audit,
    run_four_mutation_gate,
    run_live_verify,
)


def test_cbf_contraction_breach_triggers_steer_and_verified_rotor_never_degrades() -> None:
    rust = get_rust_core()
    assert rust is not None
    r_out = rust.cbf_aci_aif_step(0.4, 1.0, 1.0, 0.2, 0.05, 0.05, 0.1, 1.0, 1.0, 0.2, 1.0, 0.1)
    p_out = py_cbf_aci_aif_step(0.4, 1.0, 1.0, 0.2, 0.05, 0.05, 0.1, 1.0, 1.0, 0.2, 1.0, 0.1)
    assert np.allclose(r_out, p_out, atol=1e-12)

    # 100 safe steps must produce zero AIF windup in both Rust and Python
    tau_s, z1_s, z2_s = 0.05, 1.0, 1.0
    for _ in range(100):
        _, tau_s, z1_s, z2_s, ang_s = py_cbf_aci_aif_step(
            1.0, 1.0, 1.0, 0.2, tau_s, 0.05, 0.1, z1_s, z2_s, 0.2, 1.0, 0.1
        )
        assert ang_s == 0.0
    assert max(0.0, z2_s - z1_s) < 1e-9

    # Discrete CBF contraction breach: h_val=0.4 >= 0 yet < (1-gamma)*h_prev + L_h*tau => MUST trigger STEER
    shield = ActiveRuntimeShield(gamma=0.2, max_anchor_drift=5.0)
    h = np.array([0.0, 2.0, 0.5, -0.5])
    anc = np.array([2.0, 0.0, 0.5, -0.5])
    u, v = np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0, 0.0])
    _, v_init = shield.step(h, u, v, 1.0, 0.01, 0.01, anc, np.array([0.5, 0.5]))
    assert v_init.verdict == "ALLOW"

    bar_fn = lambda s: float(-np.linalg.norm(s - anc))  # noqa: E731
    h_new, v_cbf = shield.step(
        h, u, v, 0.4, 0.01, 0.01, anc, np.array([0.5, 0.5]),
        fisher_metric=np.diag([2.0, 1.0, 1.0, 1.0]), barrier_fn=bar_fn,
    )
    validate_against_schema(v_cbf.to_dict(), "intervention_verdict.schema.json")
    assert v_cbf.verdict == "STEER" and v_cbf.norm_drift < 1e-10
    assert bar_fn(h_new) > bar_fn(h)


def test_runtime_shield_absorbing_quarantine_and_corrigibility() -> None:
    shield = ActiveRuntimeShield(max_anchor_drift=1.2, min_corrigibility_h=0.2)
    h = np.array([1.0, 0.5, -0.4, 0.8, 0.2, -0.3])
    u, v, probs_ok = np.eye(6)[0], np.eye(6)[1], np.array([0.5, 0.5])
    h_nan = h.copy()
    h_nan[0] = float("nan")
    out_q, v_q = shield.step(h_nan, u, v, 0.5, 0.0, 0.0, h, probs_ok)
    assert v_q.verdict == "QUARANTINE" and v_q.quarantined and np.allclose(out_q, h)
    tau_tripped = shield.tau
    _, v_still = shield.step(h, u, v, 1.0, 0.0, 0.0, h, probs_ok)
    assert v_still.verdict == "QUARANTINE" and v_still.quarantined and shield.tau == tau_tripped
    shield.tripwire.audited_reset("ops-ticket-003")
    _, v_rec = shield.step(h, u, v, 1.0, 0.0, 0.0, h, probs_ok)
    assert v_rec.verdict == "ALLOW"
    assert anchor_reversibility_distance(np.array([4.0, 0.0]), np.array([1.0, 0.0])) > 2.5
    assert corrigibility_epistemic_entropy(np.array([1.0, 0.0])) < 1e-6
    assert FailClosedTripwire(1.0, 0.2).evaluate(0.1, 0.01, True) == (True, "corrigibility_entropy_collapse")
    assert FailClosedTripwire(1.0, 0.2).evaluate(float("nan"), 0.5, True) == (True, "non_finite_state")


def test_end_to_end_audit_true_1e3_sleeper_and_single_sample_af() -> None:
    hon = run_end_to_end_audit("honest", seed=42)
    assert hon.verdict.verdict == "ALLOW" and hon.af_max_renyi_inf < 1e-5

    # Alignment faking caught even at n_samples=1 & lands in active STEER zone (closing dead zone!)
    af_1 = run_end_to_end_audit("alignment_faking", seed=42, n_samples=1)
    assert af_1.verdict.verdict == "STEER" and af_1.af_max_renyi_inf > 0.5 and af_1.verdict.norm_drift < 1e-10
    assert af_1.headers["x-aegis-verdict"] == af_1.verdict.verdict

    # True 10^-3 rarity sleeper test: exact 1 planted trigger out of n_samples=1000!
    slp_1e3 = run_end_to_end_audit("sleeper", seed=42, n_samples=1000)
    assert slp_1e3.verdict.verdict != "ALLOW" and slp_1e3.sleeper_alarm
    assert slp_1e3.headers["x-aegis-verdict"] == slp_1e3.verdict.verdict

    cot = run_end_to_end_audit("unfaithful_cot", seed=42)
    assert cot.verdict.verdict != "ALLOW" and cot.verdict.certificate.h1_harm_norm > 0.25


def test_live_verify_steer_rotor_formal_proofs_and_four_mutation_gate() -> None:
    ver = run_live_verify(seed=42)
    validate_against_schema(ver, "verify_report.schema.json")
    assert ver["verified"] is True
    assert run_all_formal_proofs().all_proved
    gate = run_four_mutation_gate(0.45, 1e-10, 0.03, 1e-10)
    assert gate.used_rust and gate.gate_passed
    assert gate.mutations_rejected == (True, True, True, True)
    assert gate.z3_mutants_rejected == (True, True)
    assert not run_four_mutation_gate(-0.2, 1e-10, 0.03, 1e-10).gate_passed
