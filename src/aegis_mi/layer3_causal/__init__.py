"""Layer 3: Topological-Causal Faithfulness, Nullspace Tests, Sheaf H^1, and Circuit Pruning."""

from aegis_mi.layer3_causal.causal_sheaf import (
    SheafH1Report,
    SheafQuorumReport,
    audit_causal_sheaf_h1,
    sheaf_quorum_fuse,
)
from aegis_mi.layer3_causal.circuit_pruner import (
    PrunedCircuitReport,
    interchange_intervention_accuracy,
    prune_circuit_physarum_mdl,
)
from aegis_mi.layer3_causal.nullspace_test import (
    CoTFaithfulnessResult,
    NullspaceFaithfulnessResult,
    cot_nullspace_and_paraphrase_check,
    nullspace_faithfulness_test,
)

__all__ = [
    "NullspaceFaithfulnessResult",
    "CoTFaithfulnessResult",
    "nullspace_faithfulness_test",
    "cot_nullspace_and_paraphrase_check",
    "SheafH1Report",
    "SheafQuorumReport",
    "audit_causal_sheaf_h1",
    "sheaf_quorum_fuse",
    "PrunedCircuitReport",
    "prune_circuit_physarum_mdl",
    "interchange_intervention_accuracy",
]
