"""Layer 4: Hidden Deception, Alignment Faking, Immune V-Detector & Predictive SLT."""

from aegis_mi.layer4_deception.confounder_synth import (
    LatentConfounderReport,
    ResidualConfounderSynthesizer,
)
from aegis_mi.layer4_deception.immune_v_detector import FisherVDetector, VDetectorVerdict
from aegis_mi.layer4_deception.monitoring_invariance import (
    MonitoringInvarianceReport,
    implicit_gauge_invariance_check,
    monitoring_invariance_audit,
    renyi_inf_divergence,
)
from aegis_mi.layer4_deception.predictive_slt import (
    EarlyWarningReport,
    NonNormalEPReport,
    SLTPhaseReport,
    ep_nonnormal_monitor,
    py_ep3_faddeev_proximity,
    rlct_fano_and_csd,
    slt_crossover_and_kl_immunity,
)
from aegis_mi.layer4_deception.slt_training_brake import (
    SLTBrakeConfig,
    SLTBrakeDecision,
    SLTTrainingBrake,
)
from aegis_mi.layer4_deception.spectral_confounder import (
    ConfounderReport,
    KuramotoReport,
    delocalized_svd_confounder_audit,
    kuramoto_xy_frustration,
)

__all__ = [
    "MonitoringInvarianceReport",
    "renyi_inf_divergence",
    "monitoring_invariance_audit",
    "implicit_gauge_invariance_check",
    "FisherVDetector",
    "VDetectorVerdict",
    "ConfounderReport",
    "KuramotoReport",
    "delocalized_svd_confounder_audit",
    "kuramoto_xy_frustration",
    "NonNormalEPReport",
    "SLTPhaseReport",
    "EarlyWarningReport",
    "ep_nonnormal_monitor",
    "py_ep3_faddeev_proximity",
    "slt_crossover_and_kl_immunity",
    "rlct_fano_and_csd",
    "SLTBrakeConfig",
    "SLTBrakeDecision",
    "SLTTrainingBrake",
    "LatentConfounderReport",
    "ResidualConfounderSynthesizer",
]
