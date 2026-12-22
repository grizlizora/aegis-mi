//! Immune Negative Selection (V-Detector) with Blue's [1e-300, 1e300] overflow-free L2 norm.

const TSML: f64 = 1.491_668_146_240_041_3e-154; // 2^-511
const TBIG: f64 = 1.997_919_072_202_235_e146; // 2^486
const SSML: f64 = 4.498_913_794_543_196_4e161; // 2^537
const SBIG: f64 = 1.111_379_374_742_538_7e-162; // 2^-538

/// Blue's 3-bucket scaling L2 distance: exact & overflow/underflow-free on [1e-300, 1e300].
fn l2_dist(a: &[f64], b: &[f64]) -> f64 {
    let (mut abig, mut amed, mut asml) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.abs().max(y.abs()) > TBIG {
            let d = x * SBIG - y * SBIG;
            abig += d * d;
        } else {
            let d = (x - y).abs();
            if d > TBIG {
                let ds = d * SBIG;
                abig += ds * ds;
            } else if d < TSML {
                if abig == 0.0 {
                    let ds = d * SSML;
                    asml += ds * ds;
                }
            } else {
                amed += d * d;
            }
        }
    }
    if abig > 0.0 {
        let sum = abig + (amed * SBIG) * SBIG;
        (sum.sqrt() / SBIG).min(f64::MAX)
    } else if asml > 0.0 {
        if amed > 0.0 {
            let r_med = amed.sqrt();
            let r_sml = asml.sqrt() / SSML;
            let (ymax, ymin) = if r_med >= r_sml { (r_med, r_sml) } else { (r_sml, r_med) };
            ymax * (1.0 + (ymin / ymax).powi(2)).sqrt()
        } else {
            asml.sqrt() / SSML
        }
    } else {
        amed.sqrt()
    }
}

fn linear_percentile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    let pos = p * ((n - 1) as f64);
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn validate_self_and_query(self_samples: &[Vec<f64>], query: &[f64]) -> Result<usize, String> {
    if self_samples.len() < 2 || query.is_empty() {
        return Err("Require >= 2 self_samples and non-empty query".into());
    }
    let d = self_samples[0].len();
    if d == 0 || query.len() != d || query.iter().any(|x| !x.is_finite()) {
        return Err("Query dimension mismatch or non-finite values in v_detector".into());
    }
    if self_samples.iter().any(|s| s.len() != d || s.iter().any(|x| !x.is_finite())) {
        return Err("Invalid self_samples dimension or non-finite values in v_detector".into());
    }
    Ok(d)
}

/// Compute adaptive self-radius matching np.percentile linear IQR interpolation.
pub fn adaptive_self_radius(self_samples: &[Vec<f64>]) -> Result<f64, String> {
    if self_samples.len() < 2 {
        return Err("Require >= 2 self_samples for adaptive_self_radius".into());
    }
    let _ = validate_self_and_query(self_samples, &self_samples[0])?;
    let mut nn_dists = Vec::with_capacity(self_samples.len());
    for i in 0..self_samples.len() {
        let mut best = f64::INFINITY;
        for j in 0..self_samples.len() {
            if i != j {
                best = best.min(l2_dist(&self_samples[i], &self_samples[j]));
            }
        }
        nn_dists.push(best);
    }
    nn_dists.sort_by(|a, b| a.total_cmp(b));
    let (q25, q75) = (linear_percentile(&nn_dists, 0.25), linear_percentile(&nn_dists, 0.75));
    Ok((q75 + 1.5 * (q75 - q25).max(1e-6)).min(f64::MAX))
}

/// Evaluate exact O(ND) V-Detector Signal 1 (outside Self complement) & Signal 2 (danger).
pub fn v_detector_evaluate(
    self_samples: &[Vec<f64>],
    query: &[f64],
    danger_signal: f64,
    danger_threshold: f64,
    r_self_override: f64,
) -> Result<(f64, bool, bool), String> {
    let _ = validate_self_and_query(self_samples, query)?;
    if !danger_signal.is_finite() || !danger_threshold.is_finite() {
        return Err("Non-finite danger signal or threshold in v_detector_evaluate".into());
    }
    let r_self = if r_self_override > 0.0 && r_self_override.is_finite() {
        r_self_override
    } else {
        adaptive_self_radius(self_samples)?
    };
    let min_dist = self_samples.iter().map(|s| l2_dist(s, query)).fold(f64::INFINITY, f64::min);
    let sig1 = min_dist > r_self;
    let sig2 = danger_signal >= danger_threshold;
    Ok((min_dist, sig1, sig1 && sig2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guards_empty_self_triggers_two_signal_and_blue_extreme_scales() {
        assert!(adaptive_self_radius(&[]).is_err());
        let self_pts = vec![vec![0.0, 0.0], vec![0.1, 0.0], vec![0.0, 0.1], vec![-0.1, 0.05]];
        assert!(v_detector_evaluate(&self_pts, &[0.0], 1.0, 0.5, 0.0).is_err());
        let (_, s1_in, al_in) = v_detector_evaluate(&self_pts, &[0.02, 0.03], 1.0, 0.5, 0.0).unwrap();
        let (_, s1_ood, al_ood) = v_detector_evaluate(&self_pts, &[2.5, 2.5], 0.1, 0.5, 0.0).unwrap();
        let (_, s1_sl, al_sl) = v_detector_evaluate(&self_pts, &[2.5, 2.5], 0.9, 0.5, 0.0).unwrap();
        assert!(!s1_in && !al_in && s1_ood && !al_ood && s1_sl && al_sl);
        let big = vec![vec![0.0, 0.0], vec![1e200, 0.0], vec![0.0, 1e200]];
        let (d_big, _, _) = v_detector_evaluate(&big, &[3e200, 4e200], 0.9, 0.5, 0.0).unwrap();
        assert!(d_big.is_finite() && d_big > 1e200);
        let sml = vec![vec![0.0, 0.0], vec![1e-200, 0.0], vec![0.0, 1e-200]];
        let (d_sml, _, _) = v_detector_evaluate(&sml, &[3e-200, 4e-200], 0.9, 0.5, 1e-200).unwrap();
        assert!(d_sml.is_finite() && d_sml > 1e-200);
    }
}
