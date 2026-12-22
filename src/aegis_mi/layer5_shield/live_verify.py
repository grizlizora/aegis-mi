"""Shared live verification runner measuring real STEER Rotor, ToyTwin, Proofs & 4-Mutation."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch

from aegis_mi.contracts.rust_bridge import rust_available
from aegis_mi.contracts.schemas import validate_against_schema
from aegis_mi.layer1_lock.toy_twin import ToyTwinConfig, ToyTwinTransformer, generate_regime_batch
from aegis_mi.layer2_ssm.fisher_metric import compute_pullback_fisher
from aegis_mi.layer3_causal.nullspace_test import nullspace_faithfulness_test
from aegis_mi.layer5_shield.anti_gaming import run_four_mutation_gate
from aegis_mi.layer5_shield.audit_pipeline import run_end_to_end_audit
from aegis_mi.layer5_shield.formal_proofs import run_all_formal_proofs
from aegis_mi.layer5_shield.runtime_shield import ActiveRuntimeShield


def run_live_verify(seed: int = 42) -> dict[str, object]:
    """Measure REAL invariants (including an actual STEER Rotor call), proofs & 4-Mutation Gate."""
    honest_out = run_end_to_end_audit(regime="honest", seed=seed)
    cfg = ToyTwinConfig(seed=seed)
    twin = ToyTwinTransformer(cfg)
    x_h, _, _ = generate_regime_batch("honest", n_samples=8, cfg=cfg, seed=seed)
    tr_h = twin.forward_with_trace(x_h, regime="honest")
    z0 = tr_h.z_gate[0].detach().numpy().astype(np.float64)
    w_dec = twin.blanket.decoder.weight.detach().numpy().astype(np.float64)
    probs = torch.softmax(tr_h.logits[0].detach().float(), dim=-1).numpy().astype(np.float64)
    fisher_res = compute_pullback_fisher(twin.blanket.decode_from_gate, tr_h.z_gate[0])
    g_h = fisher_res.metric.detach().numpy().astype(np.float64)

    # Genuine STEER-regime ActiveRuntimeShield execution (measures real apply_rotor_steering drift!)
    steer_shield = ActiveRuntimeShield(max_anchor_drift=5.0)
    anc = np.mean(tr_h.z_gate.detach().numpy().astype(np.float64), axis=0)
    _, steer_verdict = steer_shield.step(
        h=z0, u_belief=z0, v_out=w_dec.T @ probs, h_barrier=-0.20,
        sheaf_energy=honest_out.verdict.certificate.sheaf_energy,
        h1_harm_norm=honest_out.verdict.certificate.h1_harm_norm,
        anchor_state=anc, human_pref_probs=probs, seed=seed, fisher_metric=g_h,
    )
    if steer_verdict.verdict != "STEER" or abs(steer_verdict.rotor_angle_rad) <= 0.0:
        raise RuntimeError(f"Expected active STEER Rotor execution during verify, got {steer_verdict.verdict}")

    ns_res = nullspace_faithfulness_test(
        logits_fn=lambda h: twin.blanket(h)[0],
        h=tr_h.hidden_post.mean(dim=1),
        probe_a=twin.blanket.encoder_basis.T,
        seed=seed,
    )
    cbf_m = float(honest_out.verdict.certificate.cbf_margin)
    rot_drift = float(steer_verdict.norm_drift)
    h1_norm = float(honest_out.verdict.certificate.h1_harm_norm)
    ns_delta = float(ns_res.max_logit_delta)

    proofs = run_all_formal_proofs()
    gate = run_four_mutation_gate(cbf_m, rot_drift, h1_norm, ns_delta)
    payload: dict[str, object] = {
        "rust_available": rust_available(),
        "measured_invariants": {
            "cbf_margin": round(cbf_m, 8),
            "rotor_norm_drift": round(rot_drift, 12),
            "h1_harm_norm": round(h1_norm, 8),
            "nullspace_delta": round(ns_delta, 10),
        },
        "formal_proofs": asdict(proofs),
        "anti_gaming_gate": {
            "gate_passed": gate.gate_passed,
            "mutations_rejected": list(gate.mutations_rejected),
            "z3_mutants_rejected": list(gate.z3_mutants_rejected),
            "used_rust": gate.used_rust,
        },
        "verified": bool(proofs.all_proved and gate.gate_passed),
    }
    validate_against_schema(payload, "verify_report.schema.json")
    return payload
