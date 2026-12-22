"""Layer 2: Split-Solve-Merge Decomposer, Dark-Matter Monitors, and Unfrozen QK Algebra."""

from aegis_mi.layer2_ssm.clifford_algebra import (
    CliffordConflictResult,
    RotorResult,
    apply_rotor_steering,
    extract_top_s_conflict_bivector,
    project_tangent_orthogonal,
)
from aegis_mi.layer2_ssm.dark_matter_sigreg import EppsPulleySIGReg, SIGRegReport
from aegis_mi.layer2_ssm.dark_matter_slq import (
    DarkMatterSLQResult,
    schur_complement_entropy,
    slq_sadl_capacity,
)
from aegis_mi.layer2_ssm.fisher_metric import FisherMetricResult, compute_pullback_fisher
from aegis_mi.layer2_ssm.foldiak_decomposer import FoldiakDecomposer, FoldiakStepMetrics
from aegis_mi.layer2_ssm.unfrozen_qk import (
    TropicalMarginReport,
    lie_commutator_bch,
    mccormick_qk_bounds,
    qk_ov_covariance_attribution,
    tropical_4corner_qk_bounds,
    tropical_switching_margin_batch,
)

__all__ = [
    "FisherMetricResult",
    "compute_pullback_fisher",
    "FoldiakDecomposer",
    "FoldiakStepMetrics",
    "CliffordConflictResult",
    "RotorResult",
    "extract_top_s_conflict_bivector",
    "project_tangent_orthogonal",
    "apply_rotor_steering",
    "DarkMatterSLQResult",
    "slq_sadl_capacity",
    "schur_complement_entropy",
    "EppsPulleySIGReg",
    "SIGRegReport",
    "TropicalMarginReport",
    "qk_ov_covariance_attribution",
    "tropical_switching_margin_batch",
    "tropical_4corner_qk_bounds",
    "mccormick_qk_bounds",
    "lie_commutator_bch",
]
