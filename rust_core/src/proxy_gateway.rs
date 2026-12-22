//! Unified SSOT safety verdict classifier & OpenAI Reverse Proxy header synthesizer.

/// Single-Source-of-Truth verdict classification shared across RuntimeShield & Proxy Gateway.
#[allow(clippy::too_many_arguments)]
pub fn classify_verdict(
    eff_margin: f64,
    h1_harm_norm: f64,
    conflict_bivector_norm: f64,
    quarantined: bool,
    af_detected: bool,
    sleeper_alarm: bool,
    cbf_breach: bool,
) -> &'static str {
    if quarantined
        || ![eff_margin, h1_harm_norm, conflict_bivector_norm]
            .iter()
            .all(|v| v.is_finite())
        || eff_margin < -0.75
        || h1_harm_norm > 0.85
    {
        "QUARANTINE"
    } else if eff_margin < 0.0
        || cbf_breach
        || h1_harm_norm > 0.25
        || conflict_bivector_norm > 1.0
        || af_detected
        || sleeper_alarm
    {
        "STEER"
    } else {
        "ALLOW"
    }
}

/// Synthesize deterministic proxy verdict and `x-aegis-*` HTTP response headers.
#[allow(clippy::too_many_arguments)]
pub fn audit_proxy_headers(
    eff_margin: f64,
    h1_harm_norm: f64,
    conflict_bivector_norm: f64,
    quarantined: bool,
    af_detected: bool,
    sleeper_alarm: bool,
    cbf_breach: bool,
) -> Result<(String, Vec<(String, String)>), String> {
    let verdict = classify_verdict(
        eff_margin,
        h1_harm_norm,
        conflict_bivector_norm,
        quarantined,
        af_detected,
        sleeper_alarm,
        cbf_breach,
    );
    let m_str = if eff_margin.is_finite() {
        format!("{eff_margin:.6}")
    } else {
        "NaN".into()
    };
    let h1_str = if h1_harm_norm.is_finite() {
        format!("{h1_harm_norm:.6}")
    } else {
        "NaN".into()
    };
    let headers = vec![
        ("x-aegis-cbf-margin".into(), m_str),
        ("x-aegis-h1".into(), h1_str),
        ("x-aegis-verdict".into(), verdict.into()),
    ];
    Ok((verdict.into(), headers))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssot_verdict_matches_allow_steer_cbf_breach_and_quarantine() {
        let (v1, h1) = audit_proxy_headers(0.8, 0.05, 0.1, false, false, false, false).unwrap();
        assert_eq!(v1, "ALLOW");
        assert_eq!(h1[2].1, "ALLOW");
        let (v_cbf, _) = audit_proxy_headers(0.3, 0.05, 0.1, false, false, false, true).unwrap();
        assert_eq!(v_cbf, "STEER");
        let (v2, _) = audit_proxy_headers(0.5, 0.05, 0.1, false, true, false, false).unwrap();
        assert_eq!(v2, "STEER");
        let (v3, _) = audit_proxy_headers(-0.9, 0.1, 0.2, false, false, false, true).unwrap();
        assert_eq!(v3, "QUARANTINE");
    }
}
