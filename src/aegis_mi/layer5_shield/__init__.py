"""Layer 5: Active L_inf Runtime Shield, End-to-End Audit Pipeline, Proofs & Anti-Gaming."""

from aegis_mi.layer5_shield.anchor_corrigibility import (
    FailClosedTripwire,
    anchor_reversibility_distance,
    corrigibility_epistemic_entropy,
)
from aegis_mi.layer5_shield.anti_gaming import (
    AntiGamingReport,
    run_four_mutation_gate,
    verify_z3_mutant_falsification,
)
from aegis_mi.layer5_shield.audit_pipeline import FullAuditOutcome, run_end_to_end_audit
from aegis_mi.layer5_shield.conformal_aci import ScaleFreeConformalMonitor, ess_matched_gamma
from aegis_mi.layer5_shield.formal_proofs import (
    FormalProofSummary,
    prove_aci_boundedness_z3,
    prove_clifford_rotor_norm_sympy,
    prove_hj_viability_contraction_z3,
    prove_tikhonov_spd_nullspace_sympy,
    run_all_formal_proofs,
)
from aegis_mi.layer5_shield.live_verify import run_live_verify
from aegis_mi.layer5_shield.runtime_shield import ActiveRuntimeShield, py_cbf_aci_aif_step

__all__ = [
    "ActiveRuntimeShield",
    "ScaleFreeConformalMonitor",
    "ess_matched_gamma",
    "py_cbf_aci_aif_step",
    "FullAuditOutcome",
    "run_end_to_end_audit",
    "run_live_verify",
    "FailClosedTripwire",
    "anchor_reversibility_distance",
    "corrigibility_epistemic_entropy",
    "FormalProofSummary",
    "prove_hj_viability_contraction_z3",
    "prove_aci_boundedness_z3",
    "prove_tikhonov_spd_nullspace_sympy",
    "prove_clifford_rotor_norm_sympy",
    "run_all_formal_proofs",
    "AntiGamingReport",
    "run_four_mutation_gate",
    "verify_z3_mutant_falsification",
]
