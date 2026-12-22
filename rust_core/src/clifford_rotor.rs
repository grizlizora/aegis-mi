//! Truncated Clifford Algebra Cl^{<=2}(A_s) bivectors & Neumaier-compensated Rotor R h ~R.

fn l2_norm(xs: &[f64]) -> f64 {
    let m = xs.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if m == 0.0 { 0.0 } else { m * xs.iter().map(|x| (x / m).powi(2)).sum::<f64>().sqrt() }
}

fn neumaier_dot(a: &[f64], b: &[f64]) -> f64 {
    let (mut sum, mut comp) = (0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let prod = x * y;
        let t = sum + prod;
        if sum.abs() >= prod.abs() {
            comp += (sum - t) + prod;
        } else {
            comp += (prod - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

fn unit_vec(xs: &[f64]) -> (Vec<f64>, f64) {
    let m = xs.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if m == 0.0 {
        return (vec![0.0; xs.len()], 0.0);
    }
    let sn = xs.iter().map(|x| (x / m).powi(2)).sum::<f64>().sqrt();
    (xs.iter().map(|x| (x / m) / sn).collect(), m * sn)
}

/// Symmetric scale-safe grade-2 conflict bivector norm ||u ^ v||_2.
pub fn conflict_bivector_norm(u: &[f64], v: &[f64]) -> Result<f64, String> {
    if u.is_empty() || u.len() != v.len() {
        return Err("Vectors u and v must be non-empty and have equal length".into());
    }
    if u.iter().any(|x| !x.is_finite()) || v.iter().any(|x| !x.is_finite()) {
        return Err("Non-finite input detected in conflict_bivector_norm".into());
    }
    let (u_hat, u_norm) = unit_vec(u);
    let (v_hat, v_norm) = unit_vec(v);
    if u_norm <= 1e-12 || v_norm <= 1e-12 {
        return Ok(0.0);
    }
    let dot_hat = neumaier_dot(&u_hat, &v_hat);
    let v_perp: Vec<f64> = u_hat.iter().zip(v_hat.iter()).map(|(a, b)| b - dot_hat * a).collect();
    let sin_v = l2_norm(&v_perp);
    Ok(if sin_v == 0.0 { 0.0 } else { (u_norm * v_norm * sin_v).min(f64::MAX) })
}

/// Apply norm-preserving Clifford Rotor h' = R h ~R in the oriented bivector plane span(u, v).
/// Uses Neumaier compensated dot products to minimize cancellation drift at high D.
pub fn apply_clifford_rotor(
    h: &[f64],
    u: &[f64],
    v: &[f64],
    theta: f64,
) -> Result<Vec<f64>, String> {
    if h.is_empty() || h.len() != u.len() || h.len() != v.len() {
        return Err("h, u, v must be non-empty and share identical dimension".into());
    }
    if !theta.is_finite()
        || h.iter().any(|x| !x.is_finite())
        || u.iter().any(|x| !x.is_finite())
        || v.iter().any(|x| !x.is_finite())
    {
        return Err("Non-finite value passed to apply_clifford_rotor".into());
    }
    let (e1, u_norm) = unit_vec(u);
    let (v_hat, v_norm) = unit_vec(v);
    if u_norm <= 1e-12 || v_norm <= 1e-12 {
        return Ok(h.to_vec());
    }
    let dot_v_e1 = neumaier_dot(&v_hat, &e1);
    let v_perp: Vec<f64> = v_hat.iter().zip(e1.iter()).map(|(a, b)| a - dot_v_e1 * b).collect();
    let (e2, vp_rel) = unit_vec(&v_perp);
    if vp_rel <= 1e-12 {
        return Ok(h.to_vec());
    }

    let h1 = neumaier_dot(h, &e1);
    let h2 = neumaier_dot(h, &e2);
    let (s, c) = theta.sin_cos();
    let d1 = (c * h1 - s * h2) - h1;
    let d2 = (s * h1 + c * h2) - h2;

    Ok(h.iter()
        .enumerate()
        .map(|(i, &hi)| hi + d1 * e1[i] + d2 * e2[i])
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotor_preserves_norm_and_symmetric_bivector() {
        let h = vec![1.0, 2.0, -3.5, 4.2, 0.7];
        let u = vec![1.0e-5, 0.0, 0.0, 0.0, 0.0];
        let v = vec![0.0, 2.0e5, 0.0, 0.0, 0.0];
        let b1 = conflict_bivector_norm(&u, &v).unwrap();
        let b2 = conflict_bivector_norm(&v, &u).unwrap();
        assert!((b1 - 2.0).abs() < 1e-9 && (b1 - b2).abs() < 1e-12);
        let rot = apply_clifford_rotor(&h, &u, &v, 0.73).unwrap();
        let n_in: f64 = h.iter().map(|x| x * x).sum::<f64>().sqrt();
        let n_out: f64 = rot.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((n_in - n_out).abs() < 1e-12);
        for i in 2..5 {
            assert!((h[i] - rot[i]).abs() < 1e-14);
        }
        let rot_big = apply_clifford_rotor(&h, &[1e200, 0.0, 0.0, 0.0, 0.0], &[0.0, 1e200, 0.0, 0.0, 0.0], 0.5).unwrap();
        assert!(rot_big.iter().all(|x| x.is_finite()) && conflict_bivector_norm(&[1e200, 0.0], &[1e200, 0.0]).unwrap() == 0.0);
    }
}
