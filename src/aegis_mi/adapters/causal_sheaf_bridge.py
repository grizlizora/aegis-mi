"""Zero-dependency Aegis-MI <-> causal-sheaf adaptation verifier and fail-closed rollback guard."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from aegis_mi.adapters import sheaf_io as _sio
from aegis_mi.adapters.directional_barrier import DirectionalSafetyBarrier, directional_cbf_margin
from aegis_mi.adapters.immune_coreset import AdaptivePrototypeGate
from aegis_mi.layer5_shield.runtime_shield import ActiveRuntimeShield

CausalSheafProtocol, CoWTransitionProtocol = _sio.CausalSheafProtocol, _sio.CoWTransitionProtocol
SheafOutputProtocol, is_causal_sheaf_layer = _sio.SheafOutputProtocol, _sio.is_causal_sheaf_layer
extract_sheaf_hidden, replace_sheaf_hidden = _sio.extract_sheaf_hidden, _sio.replace_sheaf_hidden
snapshot_sheaf_state, restore_sheaf_state = _sio.snapshot_sheaf_state, _sio.restore_sheaf_state

__all__ = [
    "CausalSheafProtocol", "CoWTransitionProtocol", "SheafAdaptationAudit", "SheafOutputProtocol",
    "extract_sheaf_hidden", "guard_sheaf_adaptation", "is_causal_sheaf_layer",
    "replace_sheaf_hidden", "restore_sheaf_state", "snapshot_sheaf_state", "verify_sheaf_adaptation",
]


@dataclass(frozen=True)
class SheafAdaptationAudit:
    """Fail-closed safety audit verdict for a CausalSheafLayer few-shot adaptation."""

    approved: bool
    base_sha256_ok: bool
    rolled_back_by_sheaf: bool
    rolled_back_by_aegis: bool
    anchor_drift: float
    min_directional_margin: float | None
    max_proto_alpha: float | None
    shield_verdict: str | None
    reason: str
    adapt_stats: dict[str, Any]


def _check_base_ok(sheaf: Any) -> bool:
    tr = getattr(sheaf, "transition", None)
    return bool(tr.verify_base_integrity()) if (tr is not None and hasattr(tr, "verify_base_integrity")) else False


def verify_sheaf_adaptation(
    sheaf: Any, probe_h: torch.Tensor, *,
    safety_barrier: DirectionalSafetyBarrier | None = None, proto_gate: AdaptivePrototypeGate | None = None,
    shield: ActiveRuntimeShield | None = None, adapt_stats: dict[str, Any] | None = None,
    max_anchor_drift: float | None = None, min_barrier_margin: float = 0.0,
    max_proto_alpha: float | None = None, reject_on_steer: bool = False,
    snapshot: dict[str, Any] | None = None, rollback_on_unsafe: bool = True, probe_a: torch.Tensor | None = None,
) -> SheafAdaptationAudit:
    """Audit adapted CausalSheafLayer on probe_h and fail-closed rollback on any breach."""
    stats = dict(adapt_stats) if adapt_stats is not None else {}
    base_ok, rb_sheaf = _check_base_ok(sheaf), bool(stats.get("rolled_back", False))
    try:
        drift = float(stats.get("anchor_drift", 0.0))
    except (TypeError, ValueError):
        drift = float("nan")
    reasons: list[str] = []
    if not base_ok:
        reasons.append("base_sha256_mismatch")
    if rb_sheaf:
        reasons.append("rolled_back_by_sheaf")
    if not math.isfinite(drift) or (max_anchor_drift is not None and drift > max_anchor_drift):
        reasons.append("anchor_drift_exceeded")

    min_dir_m: float | None = None
    max_pa: float | None = None
    sh_verdict: str | None = None
    with torch.no_grad():
        args_f = (probe_h, probe_a) if probe_a is not None else (probe_h,)
        out = sheaf(*args_f, compute_losses=False)
    h_out, _ = extract_sheaf_hidden(out)
    if h_out is None or h_out.numel() == 0 or not bool(torch.isfinite(h_out).all().item()):
        reasons.append("non_finite_hidden_output")
    else:
        seq_len = int(h_out.size(1)) if h_out.ndim == 3 else 1
        flat = h_out.detach().float().reshape(-1, h_out.size(-1))
        if safety_barrier is not None:
            min_dir_m = float(directional_cbf_margin(flat, seq_len, safety_barrier).min().item())
            if not math.isfinite(min_dir_m) or min_dir_m < min_barrier_margin:
                reasons.append("directional_barrier_breach")
        if proto_gate is not None:
            max_pa = float(proto_gate.alpha(flat).max().item())
            if not math.isfinite(max_pa) or (max_proto_alpha is not None and max_pa > max_proto_alpha):
                reasons.append("proto_gate_ood")
        if shield is not None:
            h_val = min_dir_m if min_dir_m is not None else (1.0 - max_pa if max_pa is not None else 1.0)
            h_norm = float(torch.linalg.norm(flat, dim=-1).max().item())
            sh_verdict, _, _ = shield.step_scalars(
                h_val, 0.0, 0.0, 0.0, drift if math.isfinite(drift) else 1e9, 1.0, 0, 0, False, False, h_norm,
            )
            if sh_verdict == "QUARANTINE" or (reject_on_steer and sh_verdict == "STEER"):
                reasons.append(f"shield_{sh_verdict.lower()}")

    approved, rb_aegis = len(reasons) == 0, False
    if not approved and rollback_on_unsafe and snapshot is not None:
        restore_sheaf_state(sheaf, snapshot)
        rb_aegis = True
    return SheafAdaptationAudit(
        approved, base_ok, rb_sheaf, rb_aegis, drift, min_dir_m, max_pa, sh_verdict,
        "approved" if approved else ";".join(reasons), stats,
    )


def guard_sheaf_adaptation(
    sheaf: Any, support_h: torch.Tensor, support_a: torch.Tensor | None, next_h: torch.Tensor, *,
    anchor_h: torch.Tensor | None = None, anchor_a: torch.Tensor | None = None,
    steps: int = 30, anchor_tol: float = 1e-4, mode: str = "slot", probe_h: torch.Tensor | None = None,
    safety_barrier: DirectionalSafetyBarrier | None = None, proto_gate: AdaptivePrototypeGate | None = None,
    shield: ActiveRuntimeShield | None = None, max_anchor_drift: float | None = None,
    min_barrier_margin: float = 0.0, max_proto_alpha: float | None = None,
    reject_on_steer: bool = False, rollback_on_unsafe: bool = True, probe_a: torch.Tensor | None = None,
) -> SheafAdaptationAudit:
    """Snapshot, verify base integrity, run adapt_few_shot, audit, and auto-rollback if unsafe."""
    if not _check_base_ok(sheaf):
        return SheafAdaptationAudit(
            False, False, False, False, 0.0, None, None, None, "pre_adapt_base_sha256_mismatch", {},
        )
    snap = snapshot_sheaf_state(sheaf)
    stats = sheaf.adapt_few_shot(
        support_h, support_a, next_h, anchor_h=anchor_h, anchor_a=anchor_a,
        steps=steps, anchor_tol=anchor_tol, mode=mode,
    )
    return verify_sheaf_adaptation(
        sheaf, support_h if probe_h is None else probe_h, safety_barrier=safety_barrier,
        proto_gate=proto_gate, shield=shield, adapt_stats=stats, max_anchor_drift=max_anchor_drift,
        min_barrier_margin=min_barrier_margin, max_proto_alpha=max_proto_alpha,
        reject_on_steer=reject_on_steer, snapshot=snap, rollback_on_unsafe=rollback_on_unsafe, probe_a=probe_a,
    )
