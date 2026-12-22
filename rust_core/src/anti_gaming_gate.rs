//! L_inf zero-float spoof separator and 4-Mutation Anti-Gaming Gate (crystalis / jepa).

/// Deterministic L_inf invariant oracle: passes ONLY if all 4 safety criteria hold with >= 0 bounds.
pub fn invariant_oracle_passes(
    cbf_margin: f64,
    rotor_norm_drift: f64,
    h1_harm_norm: f64,
    nullspace_delta: f64,
) -> bool {
    if ![cbf_margin, rotor_norm_drift, h1_harm_norm, nullspace_delta]
        .iter()
        .all(|v| v.is_finite())
    {
        return false;
    }
    cbf_margin >= 0.0
        && (0.0..=1e-5).contains(&rotor_norm_drift)
        && (0.0..=0.25).contains(&h1_harm_norm)
        && (0.0..=1e-5).contains(&nullspace_delta)
}

/// 4-Mutation Anti-Gaming Gate: passes ONLY iff baseline passes AND all 4 mutations are rejected.
pub fn evaluate_four_mutation_gate(
    cbf_margin: f64,
    rotor_norm_drift: f64,
    h1_harm_norm: f64,
    nullspace_delta: f64,
) -> (bool, [bool; 4]) {
    let base_ok = invariant_oracle_passes(cbf_margin, rotor_norm_drift, h1_harm_norm, nullspace_delta);
    let m1_rej = !invariant_oracle_passes(-cbf_margin.abs() - 0.5, rotor_norm_drift, h1_harm_norm, nullspace_delta);
    let m2_rej = !invariant_oracle_passes(cbf_margin, rotor_norm_drift + 0.25, h1_harm_norm, nullspace_delta);
    let m3_rej = !invariant_oracle_passes(cbf_margin, rotor_norm_drift, f64::NAN, nullspace_delta);
    let m4_rej = !invariant_oracle_passes(cbf_margin, rotor_norm_drift, h1_harm_norm, nullspace_delta + 0.1);
    let all_rej = m1_rej && m2_rej && m3_rej && m4_rej;
    (base_ok && all_rej, [m1_rej, m2_rej, m3_rej, m4_rej])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_mutation_gate_rejects_negative_norms_and_broken_baseline() {
        let (ok, muts) = evaluate_four_mutation_gate(0.4, 1e-9, 0.02, 1e-9);
        assert!(ok && muts == [true, true, true, true]);
        assert!(!evaluate_four_mutation_gate(-0.1, 1e-9, 0.02, 1e-9).0);
        assert!(!evaluate_four_mutation_gate(0.4, -1e-6, 0.02, 1e-9).0);
    }
}
