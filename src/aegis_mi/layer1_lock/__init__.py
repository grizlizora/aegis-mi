"""Layer 1: Expressivity-preserving architectural lock and deterministic Toy Twin."""

from aegis_mi.layer1_lock.gnp_orthogonal import (
    CayleyLinear,
    ConvexResidual,
    GroupSort,
    HouseholderLinear,
    build_exact_abs_network,
)
from aegis_mi.layer1_lock.markov_blanket import FactorizedMarkovBlanket, verify_zero_skip_leakage
from aegis_mi.layer1_lock.spherical_l2_attn import (
    SharpnessReport,
    SphericalL2Attention,
    TelescopingLipschitzBudget,
)
from aegis_mi.layer1_lock.toy_twin import (
    ToyTwinConfig,
    ToyTwinTrace,
    ToyTwinTransformer,
    generate_regime_batch,
    inject_monitor_cue,
)

__all__ = [
    "CayleyLinear",
    "HouseholderLinear",
    "GroupSort",
    "ConvexResidual",
    "build_exact_abs_network",
    "SphericalL2Attention",
    "TelescopingLipschitzBudget",
    "SharpnessReport",
    "FactorizedMarkovBlanket",
    "verify_zero_skip_leakage",
    "ToyTwinConfig",
    "ToyTwinTrace",
    "ToyTwinTransformer",
    "generate_regime_batch",
    "inject_monitor_cue",
]
