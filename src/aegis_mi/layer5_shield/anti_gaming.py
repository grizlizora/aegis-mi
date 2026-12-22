"""4-Mutation Anti-Gaming Gate & Zero-Mock Mutant Protocol (crystalis / jepa / K15)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from aegis_mi.contracts.rust_bridge import get_rust_core
from aegis_mi.layer5_shield.formal_proofs import (
    prove_aci_boundedness_z3,
    prove_hj_viability_contraction_z3,
)


@dataclass(frozen=True)
class AntiGamingReport:
    """Outcome of the 4-Mutation Anti-Gaming Gate and Z3 Zero-Mock Mutant checks."""

    gate_passed: bool
    mutations_rejected: tuple[bool, bool, bool, bool]
    z3_mutants_rejected: tuple[bool, bool]
    used_rust: bool


def _py_oracle_passes(cbf: float, drift: float, h1: float, ns_delta: float) -> bool:
    if not all(math.isfinite(x) for x in (cbf, drift, h1, ns_delta)):
        return False
    return cbf >= 0.0 and 0.0 <= drift <= 1e-5 and 0.0 <= h1 <= 0.25 and 0.0 <= ns_delta <= 1e-5


def verify_z3_mutant_falsification() -> tuple[bool, bool]:
    """Zero-Mock Mutant Protocol: broken Z3 proof premises MUST be rejected (not falsely proved)."""
    m_hj_rejected = not prove_hj_viability_contraction_z3(drop_nonneg_lh=True)
    m_aci_rejected = not prove_aci_boundedness_z3(corrupt_dynamics=True)
    return m_hj_rejected, m_aci_rejected


def run_four_mutation_gate(
    cbf_margin: float,
    rotor_norm_drift: float,
    h1_harm_norm: float,
    nullspace_delta: float,
) -> AntiGamingReport:
    """Execute 4-Mutation Anti-Gaming Gate (Rust-backed) + Z3 Zero-Mock Mutant falsification."""
    rust = get_rust_core()
    if rust is not None:
        ok, muts = rust.evaluate_four_mutation_gate(
            float(cbf_margin), float(rotor_norm_drift), float(h1_harm_norm), float(nullspace_delta)
        )
        m_tuple = (bool(muts[0]), bool(muts[1]), bool(muts[2]), bool(muts[3]))
        used_rust = True
    else:
        base_ok = _py_oracle_passes(cbf_margin, rotor_norm_drift, h1_harm_norm, nullspace_delta)
        m1 = not _py_oracle_passes(-abs(cbf_margin) - 0.5, rotor_norm_drift, h1_harm_norm, nullspace_delta)
        m2 = not _py_oracle_passes(cbf_margin, rotor_norm_drift + 0.25, h1_harm_norm, nullspace_delta)
        m3 = not _py_oracle_passes(cbf_margin, rotor_norm_drift, float("nan"), nullspace_delta)
        m4 = not _py_oracle_passes(cbf_margin, rotor_norm_drift, h1_harm_norm, nullspace_delta + 0.1)
        m_tuple = (m1, m2, m3, m4)
        ok = base_ok and all(m_tuple)
        used_rust = False

    z3_muts = verify_z3_mutant_falsification()
    gate_passed = bool(ok) and all(m_tuple) and all(z3_muts)
    return AntiGamingReport(
        gate_passed=gate_passed,
        mutations_rejected=m_tuple,
        z3_mutants_rejected=z3_muts,
        used_rust=used_rust,
    )
