"""Live User <-> LLM ShieldedModelHandle with callbacks, OTel, summary & context manager."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch.nn as nn

from aegis_mi.adapters.otel_exporter import OTelGenAIExporter
from aegis_mi.contracts.schemas import InterventionVerdict
from aegis_mi.layer5_shield.runtime_shield import ActiveRuntimeShield

__all__ = ["ShieldedModelHandle"]


@dataclass
class ShieldedModelHandle:
    """Live white-box hook handle capturing per-forward InterventionVerdicts & telemetry."""

    model: nn.Module
    shield: ActiveRuntimeShield
    target_module: nn.Module
    _hook_handle: Any
    verdicts: list[InterventionVerdict] = field(default_factory=list)
    on_verdict: Callable[[InterventionVerdict], None] | None = None
    otel: OTelGenAIExporter | None = None
    model_name: str = "shielded-llm"
    max_verdict_history: int | None = 4096
    _refresh_cb: Callable[[Any, Any], None] | None = field(default=None, repr=False)
    _counts: dict[str, int] = field(
        default_factory=lambda: {"ALLOW": 0, "STEER": 0, "QUARANTINE": 0}, repr=False,
    )

    @property
    def is_tripped(self) -> bool:
        """Return True if the absorbing fail-closed tripwire is latched."""
        return bool(self.shield.tripwire.tripped)

    def record(self, verdict: InterventionVerdict) -> None:
        """Record verdict into bounded history, counters, OTel exporter, and live callback."""
        self._counts[verdict.verdict] = self._counts.get(verdict.verdict, 0) + 1
        self.verdicts.append(verdict)
        if self.max_verdict_history is not None and len(self.verdicts) > self.max_verdict_history:
            del self.verdicts[: len(self.verdicts) - self.max_verdict_history]
        if self.otel is not None:
            self.otel.emit_verdict_span(verdict, model_name=self.model_name, operation="forward")
        if self.on_verdict is not None:
            self.on_verdict(verdict)

    def summary(self) -> dict[str, Any]:
        """Return live aggregate counts, tripwire state, and current ACI quantile tau."""
        allow = self._counts.get("ALLOW", 0)
        steer = self._counts.get("STEER", 0)
        quar = self._counts.get("QUARANTINE", 0)
        return {
            "total_steps": allow + steer + quar,
            "allow_count": allow,
            "steer_count": steer,
            "quarantine_count": quar,
            "tripped": self.is_tripped,
            "tripwire_reason": self.shield.tripwire.reason,
            "tau": float(self.shield.tau),
        }

    def audited_reset(self, operator_token: str) -> None:
        """Clear absorbing fail-closed tripwire with an audited operator token and reset h_prev."""
        self.shield.tripwire.audited_reset(operator_token)
        self.shield.reset_trajectory()

    def clear_verdicts(self) -> None:
        """Clear retained verdict history (counters & tripwire state remain intact)."""
        self.verdicts.clear()

    def reset_trajectory(self) -> None:
        """Reset per-prompt CBF history h_prev (preserves tripwire & tau)."""
        self.shield.reset_trajectory()

    def update_calibration(self, calibration_activations: Any, anchor_state: Any = None) -> None:
        """Refresh wrapped shield calibration/prototypes/anchor without detaching the hook."""
        if self._refresh_cb is not None:
            self._refresh_cb(calibration_activations, anchor_state)
        self.shield.reset_trajectory()

    def unwrap(self) -> None:
        """Detach the forward hook cleanly from target_module."""
        self._hook_handle.remove()

    def __enter__(self) -> ShieldedModelHandle:
        return self

    def __exit__(self, _exc_t: Any, _exc_v: Any, _exc_tb: Any) -> None:
        self.unwrap()
