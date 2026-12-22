//! Discrete HJ-Viability + Conformal ACI + Zhang-Hager AIF + Asymmetric Dwell Hysteresis.

/// Asymmetric dwell hysteresis: immediate fail-closed entry (`dwell_enter = 1`),
/// release `STEER -> ALLOW` only after `dwell_exit >= 2` clean steps with `h_eff >= h_exit > 0`.
pub fn cbf_hysteresis_step(
    in_steer: bool,
    clean_dwell: usize,
    h_eff: f64,
    deficit: f64,
    h_exit: f64,
    dwell_exit: usize,
) -> (bool, usize) {
    if !h_eff.is_finite() || !deficit.is_finite() || h_eff < 0.0 || deficit > 1e-12 {
        return (true, 0);
    }
    if in_steer {
        let exit_band = if h_exit.is_finite() && h_exit > 0.0 { h_exit } else { 0.05 };
        if h_eff >= exit_band {
            let next_dwell = clean_dwell.saturating_add(1);
            if next_dwell >= dwell_exit.max(1) { (false, 0) } else { (true, next_dwell) }
        } else {
            (true, 0)
        }
    } else {
        (false, 0)
    }
}

/// Single deterministic Layer 5 shield update using real discrete CBF constraint:
///   h_{k+1} >= (1 - gamma) * h_prev + L_h * tau_next,
/// relativistic Zhang-Hager reservoir (`reservoir_b`), and smooth tanh-compressed rotor angle.
/// Returns (effective_margin, tau_next, z1_next, z2_next, rotor_angle_rad).
#[allow(clippy::too_many_arguments)]
pub fn cbf_aci_aif_step(
    h_val: f64,
    h_prev: f64,
    l_h: f64,
    gamma: f64,
    tau: f64,
    alpha_target: f64,
    eta_aci: f64,
    aif_z1: f64,
    aif_z2: f64,
    theta_ref: f64,
    mu_rate: f64,
    dt: f64,
) -> Result<(f64, f64, f64, f64, f64), String> {
    let inputs = [
        h_val, h_prev, l_h, gamma, tau, alpha_target, eta_aci, aif_z1, aif_z2, theta_ref, mu_rate, dt,
    ];
    if inputs.iter().any(|v| !v.is_finite())
        || l_h < 0.0
        || !(0.0..=1.0).contains(&gamma)
        || !(0.0..=1.0).contains(&alpha_target)
        || eta_aci < 0.0
        || dt < 0.0
    {
        return Err("Invalid or non-finite parameters in cbf_aci_aif_step".into());
    }
    let eff_margin = h_val - l_h * tau;
    let cbf_rhs = (1.0 - gamma) * h_prev.max(0.0) + l_h * tau;
    let violated = if eff_margin < 0.0 || h_val < cbf_rhs { 1.0 } else { 0.0 };
    let tau_next = (tau + eta_aci * (violated - alpha_target)).clamp(0.0, 5.0);

    let deficit_now = ((1.0 - gamma) * h_prev.max(0.0) + l_h * tau_next - h_val).max(0.0);
    let x_obs = (-eff_margin).max(deficit_now);

    // Anti-windup Antithetic Integral Feedback + Relativistic Zhang-Hager reservoir_b
    let annih = (aif_z1 * aif_z2).clamp(0.0, 10.0);
    let (z1_next, z2_next) = if x_obs <= 1e-12 {
        let z1_n = (aif_z1 + dt * (theta_ref - 0.5 * aif_z1)).clamp(0.0, 20.0);
        let z2_n = (aif_z2 + dt * (theta_ref - 0.5 * aif_z2)).clamp(0.0, 20.0);
        (z1_n, z2_n)
    } else {
        let dz1 = if dt <= 0.0 { 0.0 } else { dt * (theta_ref - annih) };
        let dz2 = if dt <= 0.0 { 0.0 } else { dt * (mu_rate * x_obs - annih) };
        ((aif_z1 + dz1).clamp(0.0, 20.0), (aif_z2 + dz2).clamp(0.0, 20.0))
    };
    let excess = (z2_next - z1_next).max(0.0);
    let reservoir_b = excess / (1.0 + 0.25 * excess * excess).sqrt();
    let aif_gain = (1.0 + 0.30 * reservoir_b).clamp(1.0, 2.5);

    let rotor_angle = if eff_margin >= 0.0 && deficit_now <= 1e-12 {
        0.0
    } else {
        let half_pi = std::f64::consts::FRAC_PI_2;
        let raw = deficit_now.max(-eff_margin) * aif_gain;
        (half_pi * (raw / half_pi).tanh()).clamp(0.0, half_pi)
    };
    Ok((eff_margin, tau_next, z1_next, z2_next, rotor_angle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cbf_respects_gamma_hysteresis_and_zero_safe_step_aif_windup() {
        let (mut z1, mut z2, mut tau) = (1.0, 1.0, 0.05);
        for _ in 0..100 {
            let (m, tn, n1, n2, ang) =
                cbf_aci_aif_step(1.0, 1.0, 1.0, 0.2, tau, 0.05, 0.1, z1, z2, 0.2, 1.0, 0.1).unwrap();
            assert!(m > 0.0 && ang == 0.0);
            tau = tn;
            z1 = n1;
            z2 = n2;
        }
        assert!((z2 - z1).max(0.0) < 1e-9);
        let (_, _, _, _, ang_br) =
            cbf_aci_aif_step(0.4, 1.0, 1.0, 0.2, 0.05, 0.05, 0.1, 1.0, 1.0, 0.2, 1.0, 0.1).unwrap();
        let (_, _, _, _, ang_relax) =
            cbf_aci_aif_step(0.4, 1.0, 1.0, 0.8, 0.05, 0.05, 0.1, 1.0, 1.0, 0.2, 1.0, 0.1).unwrap();
        assert!(ang_br > ang_relax && ang_br > 0.0);
        let (s1, d1) = cbf_hysteresis_step(false, 0, -0.1, 0.1, 0.05, 2);
        let (s2, d2) = cbf_hysteresis_step(s1, d1, 0.2, 0.0, 0.05, 2);
        let (s3, d3) = cbf_hysteresis_step(s2, d2, 0.2, 0.0, 0.05, 2);
        assert!(s1 && s2 && d2 == 1 && !s3 && d3 == 0);
        let (_, _, z1_0, z2_0, ang_0) =
            cbf_aci_aif_step(-1e200, 1.0, 1.0, 0.2, 0.05, 0.05, 0.1, 1.0, 1.0, 0.2, 1e200, 0.0).unwrap();
        assert!(z1_0.is_finite() && z2_0.is_finite() && ang_0.is_finite());
    }
}
