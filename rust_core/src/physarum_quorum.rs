//! Scale-free Physarum conductance pruning (Jaccard stop) and Spin-Glass Quorum Backbone.

/// Scale-free Physarum conductance dynamics on edge attribution magnitudes.
/// Adapts threshold automatically to mean active conductance (zero hard magic thresholds).
pub fn physarum_prune(
    edge_scores: &[f64],
    max_steps: usize,
    jaccard_tol: f64,
) -> Result<(Vec<f64>, Vec<bool>, usize), String> {
    if edge_scores.is_empty() || edge_scores.iter().any(|v| !v.is_finite()) {
        return Err("edge_scores must be non-empty and finite".into());
    }
    let n = edge_scores.len();
    let flux: Vec<f64> = edge_scores.iter().map(|v| v.abs()).collect();
    let max_flux = flux.iter().copied().fold(0.0_f64, f64::max);
    if max_flux <= 1e-15 {
        return Ok((vec![0.0; n], vec![false; n], 0));
    }
    let mut d: Vec<f64> = flux.iter().map(|f| f / max_flux).collect();
    let mut prev_mask = vec![true; n];
    let mut steps = 0usize;

    for step in 1..=max_steps.max(1) {
        steps = step;
        let q: Vec<f64> = d.iter().zip(flux.iter()).map(|(di, fi)| di * (fi / max_flux)).collect();
        let q_max = q.iter().copied().fold(1e-15_f64, f64::max);
        for i in 0..n {
            d[i] = 0.5 * (d[i] + q[i] / q_max);
        }
        let mean_d = d.iter().sum::<f64>() / (n as f64);
        let mask: Vec<bool> = d.iter().map(|&val| val >= mean_d).collect();
        let inter = prev_mask
            .iter()
            .zip(mask.iter())
            .filter(|(a, b)| **a && **b)
            .count();
        let uni = prev_mask
            .iter()
            .zip(mask.iter())
            .filter(|(a, b)| **a || **b)
            .count();
        let jaccard = if uni == 0 { 1.0 } else { (inter as f64) / (uni as f64) };
        prev_mask = mask;
        if step >= 2 && (1.0 - jaccard) <= jaccard_tol {
            break;
        }
    }
    Ok((d, prev_mask, steps))
}

/// Spin-Glass Quorum Backbone: retain edges surviving in >= min_quorum fraction (e.g. 0.80).
pub fn quorum_backbone(masks: &[Vec<bool>], min_quorum: f64) -> Result<Vec<bool>, String> {
    if masks.is_empty() || !(0.0..=1.0).contains(&min_quorum) {
        return Err("Need non-empty masks and min_quorum in [0, 1]".into());
    }
    let m = masks[0].len();
    if masks.iter().any(|row| row.len() != m) {
        return Err("All perturbation masks must have equal length".into());
    }
    let total = masks.len() as f64;
    let mut out = vec![false; m];
    for e in 0..m {
        let count = masks.iter().filter(|row| row[e]).count() as f64;
        out[e] = (count / total) + 1e-12 >= min_quorum;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physarum_prunes_noise_and_quorum_keeps_backbone() {
        let (cond, mask, steps) = physarum_prune(&[10.0, 9.5, 0.05, 0.02, 0.01], 25, 1e-3).unwrap();
        assert!(steps >= 2 && mask[0] && mask[1] && !mask[3] && !mask[4]);
        assert!(cond[0] > cond[4]);
        let qb = quorum_backbone(
            &[
                vec![true, true, false],
                vec![true, true, true],
                vec![true, true, false],
                vec![true, false, false],
                vec![true, true, false],
            ],
            0.8,
        )
        .unwrap();
        assert_eq!(qb, vec![true, true, false]);
    }
}
