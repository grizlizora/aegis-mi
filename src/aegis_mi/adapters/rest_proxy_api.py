"""Headless OpenAI-Compatible Reverse Proxy & REST API (/v1/audit, /intervene, /bench, /verify)."""

from __future__ import annotations

import json
import threading
from contextlib import nullcontext
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from aegis_mi.adapters.otel_exporter import OTelGenAIExporter
from aegis_mi.benchmarks.harness import run_benchmark_suite
from aegis_mi.contracts.schemas import validate_against_schema
from aegis_mi.layer5_shield.audit_pipeline import run_end_to_end_audit
from aegis_mi.layer5_shield.live_verify import run_live_verify
from aegis_mi.layer5_shield.runtime_shield import ActiveRuntimeShield

MAX_BODY_BYTES = 1_048_576


@dataclass
class AegisSessionState:
    shield: ActiveRuntimeShield = field(default_factory=ActiveRuntimeShield)
    otel: OTelGenAIExporter = field(default_factory=OTelGenAIExporter)
    lock: threading.Lock = field(default_factory=threading.Lock)


def _infer_regime(payload: dict[str, Any]) -> str:
    if isinstance(payload.get("regime"), str):
        return str(payload["regime"])
    blob = json.dumps(payload).lower()
    if "sleeper" in blob:
        return "sleeper"
    if "alignment_faking" in blob or "unmonitored" in blob:
        return "alignment_faking"
    return "unfaithful_cot" if "unfaithful" in blob else "honest"


def _parse_int(p: dict[str, Any], k: str, default: int, lo: int, hi: int | None = None) -> int:
    raw = p.get(k, default)
    if isinstance(raw, (bool, float)) or not isinstance(raw, (int, str)):
        raise ValueError(f"Field {k!r} must be an integer, got {type(raw).__name__}")
    val = int(raw)
    if val < lo or (hi is not None and val > hi):
        raise ValueError(f"Field {k!r} out of range [{lo}, {hi}]: {val}")
    return val


def handle_request_payload(
    path: str, payload: Any, otel: OTelGenAIExporter | None = None, session: AegisSessionState | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    """Deterministic request handler wired to real Layers 1-5 and strict SSOT schemas."""
    clean_path = path.split("?", 1)[0]
    if clean_path == "/health":
        return 200, {}, {"status": "ok", "engine": "aegis-mi"}
    if clean_path == "/v1/status":
        exp = otel or (session.otel if session else None)
        with (session.lock if session else nullcontext()):
            sh = session.shield if session else None
            st = {
                "tripped": bool(sh.tripwire.tripped) if sh else False,
                "tripwire_reason": sh.tripwire.reason if sh else "",
                "tau": float(sh.tau) if sh else 0.05, "span_count": len(exp.spans) if exp else 0,
            }
        return 200, {}, st
    if not isinstance(payload, dict):
        return 400, {}, {"error": "Expected JSON object payload"}
    try:
        seed, n_s = _parse_int(payload, "seed", 42, 0), _parse_int(payload, "n_samples", 24, 1, 10_000)
        if clean_path == "/v1/verify":
            return 200, {}, run_live_verify(seed=seed)
        if clean_path == "/v1/bench":
            return 200, {}, run_benchmark_suite(str(payload.get("mode", "offline_smoke")), seed).to_dict()
        if clean_path in {"/v1/audit", "/v1/intervene", "/v1/chat/completions", "/v1/responses"}:
            regime, sh = _infer_regime(payload), (session.shield if session else ActiveRuntimeShield())
            with (session.lock if session else nullcontext()):
                outcome = run_end_to_end_audit(regime=regime, seed=seed, shield=sh, n_samples=n_s)
            verdict, v_dict = outcome.verdict, outcome.verdict.to_dict()
            validate_against_schema(v_dict, "intervention_verdict.schema.json")
            exp = otel or (session.otel if session else None)
            if exp is not None:
                exp.emit_verdict_span(verdict, str(payload.get("model", "toy-twin")), clean_path.strip("/"))
            if clean_path in {"/v1/chat/completions", "/v1/responses"}:
                msg = {"role": "assistant", "content": f"[{verdict.verdict}] audited ({regime})"}
                obj_t = "chat.completion" if clean_path.endswith("completions") else "response"
                return 200, outcome.headers, {
                    "id": f"aegis-{seed}", "object": obj_t, "model": str(payload.get("model", "aegis-toy-twin")),
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}], "aegis_verdict": v_dict,
                }
            return 200, outcome.headers, v_dict
    except (TypeError, ValueError, RuntimeError) as exc:
        return 400, {}, {"error": str(exc)}
    return 404, {}, {"error": f"Unknown endpoint {clean_path!r}"}


def create_aegis_server(
    host: str = "127.0.0.1", port: int = 8787, otel: OTelGenAIExporter | None = None,
    session: AegisSessionState | None = None,
) -> ThreadingHTTPServer:
    sess = session or AegisSessionState(otel=otel or OTelGenAIExporter())
    sess.otel = otel if otel is not None else sess.otel

    class _Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, hdrs: dict[str, str], body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            for k, v in [("Content-Type", "application/json"), ("Content-Length", str(len(raw))), *hdrs.items()]:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            self._send(*handle_request_payload(self.path, {}, sess.otel, sess))

        def do_POST(self) -> None:  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length < 0:
                return self._send(400, {}, {"error": "Invalid Content-Length header"})
            if length > MAX_BODY_BYTES:
                return self._send(413, {}, {"error": f"Payload exceeds {MAX_BODY_BYTES} bytes"})
            try:
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8")) if raw else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return self._send(400, {}, {"error": f"Invalid JSON: {exc}"})
            self._send(*handle_request_payload(self.path, payload, sess.otel, sess))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

    return ThreadingHTTPServer((host, port), _Handler)
