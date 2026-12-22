"""Headless market protocols: wrap_shield, OpenAI Reverse Proxy, REST API, OTel GenAI."""

from aegis_mi.adapters.causal_sheaf_bridge import (
    SheafAdaptationAudit,
    guard_sheaf_adaptation,
    is_causal_sheaf_layer,
    verify_sheaf_adaptation,
)
from aegis_mi.adapters.directional_barrier import DirectionalSafetyBarrier, fit_directional_barrier
from aegis_mi.adapters.immune_coreset import AdaptivePrototypeGate, smoothstep_c1
from aegis_mi.adapters.layer_resolver import resolve_target_module
from aegis_mi.adapters.ndif_models import list_ndif_running_models, select_best_ndif_model
from aegis_mi.adapters.ndif_remote import (
    AlignmentFakingPromptPair,
    NDIFAuditReport,
    load_ndif_api_key,
    run_ndif_alignment_faking_audit,
)
from aegis_mi.adapters.optimizer_bridge import (
    AegisOptimizerBridge,
    BridgeConfig,
    BridgeStepReport,
    attach_slt_brake,
)
from aegis_mi.adapters.otel_exporter import OTelGenAIExporter
from aegis_mi.adapters.rest_proxy_api import (
    AegisSessionState,
    create_aegis_server,
    handle_request_payload,
)
from aegis_mi.adapters.wrap_shield import ShieldedModelHandle, wrap_shield

__all__ = [
    "AdaptivePrototypeGate",
    "AegisOptimizerBridge",
    "BridgeConfig",
    "BridgeStepReport",
    "DirectionalSafetyBarrier",
    "SheafAdaptationAudit",
    "attach_slt_brake",
    "fit_directional_barrier",
    "guard_sheaf_adaptation",
    "is_causal_sheaf_layer",
    "smoothstep_c1",
    "verify_sheaf_adaptation",
    "resolve_target_module",
    "ShieldedModelHandle",
    "wrap_shield",
    "AegisSessionState",
    "create_aegis_server",
    "handle_request_payload",
    "OTelGenAIExporter",
    "AlignmentFakingPromptPair",
    "NDIFAuditReport",
    "list_ndif_running_models",
    "load_ndif_api_key",
    "run_ndif_alignment_faking_audit",
    "select_best_ndif_model",
]
