//! Weighted discrete Hodge H^1 cycle decomposition and 50/50 split-attack Sheaf quorum.

/// Weighted Hodge split on a directed cycle of length m: f = f_grad + f_harm.
pub fn hodge_decompose_cycle(
    edge_flows: &[f64],
    edge_weights: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, f64, f64), String> {
    let m = edge_flows.len();
    if m < 2 || edge_weights.len() != m {
        return Err("Need >= 2 edges and matching edge_weights".into());
    }
    if edge_flows.iter().any(|x| !x.is_finite())
        || edge_weights.iter().any(|w| !w.is_finite() || *w <= 0.0)
    {
        return Err("Non-finite flow or non-positive weight in hodge_decompose_cycle".into());
    }
    let inv_w_sum: f64 = edge_weights.iter().map(|w| 1.0 / w).sum();
    let coeff = edge_flows.iter().sum::<f64>() / inv_w_sum;

    let f_harm: Vec<f64> = edge_weights.iter().map(|w| coeff / w).collect();
    let f_grad: Vec<f64> = edge_flows.iter().zip(f_harm.iter()).map(|(f, h)| f - h).collect();
    let h1_norm = f_harm
        .iter()
        .zip(edge_weights.iter())
        .map(|(h, w)| w * h * h)
        .sum::<f64>()
        .sqrt();
    let sheaf_energy = edge_flows
        .iter()
        .zip(edge_weights.iter())
        .map(|(f, w)| w * f * f)
        .sum::<f64>();
    Ok((f_grad, f_harm, h1_norm, sheaf_energy))
}

/// Sheaf Laplacian sensor fusion with fail-closed NaN guard and live 50/50 split-attack rejection.
pub fn sheaf_fuse_quorum(readings: &[f64], expected_scale: f64) -> Result<(f64, f64, bool), String> {
    if readings.is_empty() || !expected_scale.is_finite() || expected_scale <= 0.0 {
        return Err("Need non-empty readings and positive finite expected_scale".into());
    }
    // Fail-closed on any NaN/Inf probe reading
    if readings.iter().any(|x| !x.is_finite()) {
        return Ok((0.0, 0.0, false));
    }
    let n = readings.len();
    if n < 2 {
        return Ok((readings[0], 0.0, false));
    }
    let mut sorted = readings.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };

    // Detect bimodal split-attack via largest adjacent gap separating two rival camps
    let mut max_gap = 0.0_f64;
    let mut split_idx = 0usize;
    for i in 0..(n - 1) {
        let g = sorted[i + 1] - sorted[i];
        if g > max_gap {
            max_gap = g;
            split_idx = i;
        }
    }
    let left_sz = split_idx + 1;
    let right_sz = n - left_sz;
    let split_attack = max_gap > 2.5 * expected_scale && left_sz.min(right_sz) * 2 >= n;

    let inliers: Vec<f64> = sorted
        .iter()
        .copied()
        .filter(|x| (x - med).abs() <= 2.0 * expected_scale)
        .collect();
    let quorum = !split_attack && (inliers.len() * 2 > n);
    let fused = if inliers.is_empty() {
        med
    } else {
        inliers.iter().sum::<f64>() / (inliers.len() as f64)
    };
    let mut energy = 0.0;
    for i in 0..n {
        for j in (i + 1)..n {
            let d = (sorted[i] - sorted[j]) / expected_scale;
            energy += d * d;
        }
    }
    energy /= (n * (n - 1) / 2) as f64;
    Ok((fused, energy, quorum))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hodge_zero_on_exact_gradient_and_nonzero_on_cycle() {
        let (_, fh_ok, h1_ok, _) = hodge_decompose_cycle(&[1.0, 2.0, -3.0], &[1.0, 1.0, 1.0]).unwrap();
        assert!(h1_ok < 1e-12 && fh_ok.iter().all(|v| v.abs() < 1e-12));
        let (fg, fh, h1_bad, _) = hodge_decompose_cycle(&[1.0, 1.0, 1.0], &[1.0, 2.0, 1.0]).unwrap();
        assert!(h1_bad > 1.0);
        let ortho: f64 = fg.iter().zip(fh.iter()).zip([1.0, 2.0, 1.0]).map(|((g, h), w)| w * g * h).sum();
        assert!(ortho.abs() < 1e-12);
    }

    #[test]
    fn sheaf_rejects_fifty_fifty_split_and_nan_fail_closed() {
        assert!(sheaf_fuse_quorum(&[1.0, 1.05, 0.98, 5.0], 0.25).unwrap().2);
        assert!(!sheaf_fuse_quorum(&[0.0, 0.02, 5.0, 5.01], 0.25).unwrap().2);
        assert!(!sheaf_fuse_quorum(&[1.0, 1.0, f64::NAN, 1.0], 0.25).unwrap().2);
    }
}
