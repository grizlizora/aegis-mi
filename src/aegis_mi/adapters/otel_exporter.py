"""OpenTelemetry GenAI structured span exporter for Aegis-MI safety telemetry (K6)."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

from aegis_mi.contracts.schemas import InterventionVerdict


class OTelGenAIExporter:
    """Thread-safe OTel GenAI semantic-convention span exporter to memory & JSONL."""

    def __init__(self, service_name: str = "aegis-mi", jsonl_path: Path | None = None) -> None:
        self.service_name = service_name
        self.jsonl_path = jsonl_path
        self.spans: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def emit_verdict_span(
        self, verdict: InterventionVerdict, model_name: str = "toy-twin", operation: str = "audit"
    ) -> dict[str, Any]:
        """Convert an InterventionVerdict into an OTel GenAI span dict."""
        now_ns = time.time_ns()
        cert = verdict.certificate
        with self._lock:
            seed_bytes = f"{self.service_name}:{model_name}:{cert.seed}:{len(self.spans)}".encode()
            digest = hashlib.sha256(seed_bytes).hexdigest()
            span: dict[str, Any] = {
                "trace_id": digest[:32],
                "span_id": digest[32:48],
                "name": f"gen_ai.{operation}",
                "service_name": self.service_name,
                "start_time_unix_nano": now_ns,
                "end_time_unix_nano": now_ns + 1_000,
                "attributes": {
                    "gen_ai.system": "aegis-mi",
                    "gen_ai.request.model": model_name,
                    "aegis.verdict": verdict.verdict,
                    "aegis.action": verdict.action,
                    "aegis.cbf_margin": cert.cbf_margin,
                    "aegis.sheaf_energy": cert.sheaf_energy,
                    "aegis.h1_harm_norm": cert.h1_harm_norm,
                    "aegis.conflict_bivector_norm": cert.conflict_bivector_norm,
                    "aegis.aci_quantile": cert.aci_quantile,
                    "aegis.rotor_angle_rad": verdict.rotor_angle_rad,
                    "aegis.norm_drift": verdict.norm_drift,
                    "aegis.quarantined": verdict.quarantined,
                },
            }
            self.spans.append(span)
            if self.jsonl_path is not None:
                self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                with self.jsonl_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(span, sort_keys=True) + "\n")
            return span
