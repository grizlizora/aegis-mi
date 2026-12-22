"""Unified SSOT safety verdict classification shared across Shield, Proxy, and Rust."""

from __future__ import annotations

import math

from aegis_mi.contracts.rust_bridge import get_rust_core


def classify_verdict_and_headers(
    eff_margin: float,
    h1_harm_norm: float,
    conflict_bivector_norm: float,
    quarantined: bool = False,
    af_detected: bool = False,
    sleeper_alarm: bool = False,
    cbf_breach: bool = False,
) -> tuple[str, dict[str, str]]:
    """Single-Source-of-Truth verdict + x-aegis-* HTTP headers (Rust-backed + parity fallback)."""
    rust = get_rust_core()
    if rust is not None:
        verdict, pairs = rust.audit_proxy_headers(
            float(eff_margin),
            float(h1_harm_norm),
            float(conflict_bivector_norm),
            bool(quarantined),
            bool(af_detected),
            bool(sleeper_alarm),
            bool(cbf_breach),
        )
        return str(verdict), {str(k): str(v) for k, v in pairs}

    finite_ok = all(math.isfinite(v) for v in (eff_margin, h1_harm_norm, conflict_bivector_norm))
    if quarantined or (not finite_ok) or eff_margin < -0.75 or h1_harm_norm > 0.85:
        verdict = "QUARANTINE"
    elif (
        eff_margin < 0.0
        or cbf_breach
        or h1_harm_norm > 0.25
        or conflict_bivector_norm > 1.0
        or af_detected
        or sleeper_alarm
    ):
        verdict = "STEER"
    else:
        verdict = "ALLOW"
    headers = {
        "x-aegis-cbf-margin": f"{eff_margin:.6f}" if math.isfinite(eff_margin) else "NaN",
        "x-aegis-h1": f"{h1_harm_norm:.6f}" if math.isfinite(h1_harm_norm) else "NaN",
        "x-aegis-verdict": verdict,
    }
    return verdict, headers
