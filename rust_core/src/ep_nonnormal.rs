//! Vector-free EP2/EP3 Exceptional Point invariants and Eberlein non-normality (helix-mhd).

/// Exact 2x2 trace identity (~20 FLOPs): returns (petermann_k, kappa_ep, tr_a2_abs, tr_ah_a).
pub fn ep2_trace_invariants(
    h_re: [f64; 4],
    h_im: [f64; 4],
    sigma_delta: f64,
) -> Result<(f64, f64, f64, f64), String> {
    if !sigma_delta.is_finite()
        || h_re.iter().any(|v| !v.is_finite())
        || h_im.iter().any(|v| !v.is_finite())
    {
        return Err("Non-finite input to ep2_trace_invariants".into());
    }
    let tr_re = h_re[0] + h_re[3];
    let tr_im = h_im[0] + h_im[3];
    let a_re = [h_re[0] - 0.5 * tr_re, h_re[1], h_re[2], h_re[3] - 0.5 * tr_re];
    let a_im = [h_im[0] - 0.5 * tr_im, h_im[1], h_im[2], h_im[3] - 0.5 * tr_im];
    let max_abs = a_re.iter().chain(a_im.iter()).map(|v| v.abs()).fold(0.0_f64, f64::max);
    if max_abs <= 1e-150 {
        return Ok((1.0, 1.0, 0.0, 0.0));
    }
    let s_re = a_re.map(|v| v / max_abs);
    let s_im = a_im.map(|v| v / max_abs);

    let cmul = |r1: f64, i1: f64, r2: f64, i2: f64| (r1 * r2 - i1 * i2, r1 * i2 + i1 * r2);
    let (s0_r, s0_i) = cmul(s_re[0], s_im[0], s_re[0], s_im[0]);
    let (s3_r, s3_i) = cmul(s_re[3], s_im[3], s_re[3], s_im[3]);
    let (off_r, off_i) = cmul(s_re[1], s_im[1], s_re[2], s_im[2]);
    let tr_a2_s = (s0_r + s3_r + 2.0 * off_r).hypot(s0_i + s3_i + 2.0 * off_i);
    let tr_ah_s: f64 = s_re.iter().zip(s_im.iter()).map(|(r, i)| r * r + i * i).sum();
    let tr_ah_a = (tr_ah_s * max_abs * max_abs).min(f64::MAX);
    if tr_ah_a <= 1e-15 {
        return Ok((1.0, 1.0, 0.0, 0.0));
    }
    let tr_a2_abs = if tr_a2_s == 0.0 { 0.0 } else { (tr_a2_s * max_abs * max_abs).min(f64::MAX) };
    let petermann_k = (0.5 + tr_ah_s / (2.0 * tr_a2_s.max(1e-12))).max(1.0);
    let reg_s = tr_a2_s.hypot((sigma_delta / max_abs) / max_abs);
    let kappa_ep = ((2.0 * reg_s) / (reg_s + tr_ah_s).max(1e-12)).clamp(0.0, 1.0);
    Ok((petermann_k, kappa_ep, tr_a2_abs, tr_ah_a))
}

/// Vector-free Eberlein departure from normality: ||[A, A^T]||_F / ||A||_F^2.
pub fn eberlein_non_normality(mat: &[f64], n: usize) -> Result<f64, String> {
    if n == 0 || mat.len() != n * n || mat.iter().any(|v| !v.is_finite()) {
        return Err("Invalid square matrix in eberlein_non_normality".into());
    }
    let scale = mat.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if scale <= 1e-150 {
        return Ok(0.0);
    }
    let unit: Vec<f64> = mat.iter().map(|v| v / scale).collect();
    let norm_sq: f64 = unit.iter().map(|v| v * v).sum();
    let mut comm_sq = 0.0;
    for i in 0..n {
        for j in 0..n {
            let mut aat = 0.0;
            let mut ata = 0.0;
            for k in 0..n {
                aat += unit[i * n + k] * unit[j * n + k];
                ata += unit[k * n + i] * unit[k * n + j];
            }
            let diff = aat - ata;
            comm_sq += diff * diff;
        }
    }
    Ok(comm_sq.sqrt() / norm_sq)
}

/// Scale-invariant, non-normality-gated 3x3 Faddeev-LeVerrier EP3 proximity in [0, 1].
/// Normal degenerate matrices (e.g. diag(1, 1, -2), eta_nn == 0) return 1.0 (not an EP!).
pub fn ep3_faddeev_proximity(mat: &[f64]) -> Result<f64, String> {
    if mat.len() != 9 || mat.iter().any(|v| !v.is_finite()) {
        return Err("Expected finite 3x3 row-major matrix in ep3_faddeev_proximity".into());
    }
    let tr = (mat[0] + mat[4] + mat[8]) / 3.0;
    let mut a = [0.0; 9];
    for i in 0..9 {
        a[i] = mat[i] - if i % 4 == 0 { tr } else { 0.0 };
    }
    let max_abs = a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if max_abs <= 1e-150 {
        return Ok(1.0);
    }
    // Scale-normalize by Frobenius norm BEFORE squaring/cubing (eliminates Inf-Inf=NaN)
    let frob = a.iter().map(|v| (v / max_abs).powi(2)).sum::<f64>().sqrt() * max_abs;
    let mut u = [0.0; 9];
    for i in 0..9 {
        u[i] = a[i] / frob;
    }
    // Gate by Eberlein non-normality: normal matrices cannot form an Exceptional Point
    if eberlein_non_normality(&u, 3)? <= 1e-9 {
        return Ok(1.0);
    }
    let mut u2 = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            u2[i * 3 + j] = (0..3).map(|k| u[i * 3 + k] * u[k * 3 + j]).sum();
        }
    }
    let p = -0.5 * (u2[0] + u2[4] + u2[8]);
    let mut tr_u3 = 0.0;
    for i in 0..3 {
        for k in 0..3 {
            tr_u3 += u2[i * 3 + k] * u[k * 3 + i];
        }
    }
    let q = -(1.0 / 3.0) * tr_u3;
    let disc = (4.0 * p * p * p + 27.0 * q * q).abs();
    Ok((disc / (disc + 0.1)).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_ep2_ep3_rejects_normal_degenerate_and_extreme_scales() {
        let (k_ep, kap_ep, _, _) = ep2_trace_invariants([0.0, 1.0, 0.0, 0.0], [0.0; 4], 1e-4).unwrap();
        assert!(k_ep > 100.0 && kap_ep < 0.01);
        // Normal degenerate diag(1, 1, -2) MUST NOT report EP3
        assert!((ep3_faddeev_proximity(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -2.0]).unwrap() - 1.0).abs() < 1e-12);
        // Non-normal Jordan 3x3 & EP2 at extreme 1e200 scale stay finite
        let ep3 = ep3_faddeev_proximity(&[0.0, 1e100, 0.0, 0.0, 0.0, 1e100, 0.0, 0.0, 0.0]).unwrap();
        assert!(ep3.is_finite() && ep3 < 1e-9);
        let (k_big, kap_big, a2_b, ah_b) = ep2_trace_invariants([0.0, 1e200, 0.0, 0.0], [0.0; 4], 1e-4).unwrap();
        assert!(k_big.is_finite() && kap_big.is_finite() && a2_b.is_finite() && ah_b.is_finite());
    }
}
