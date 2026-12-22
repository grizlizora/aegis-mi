//! Bilinear McCormick convex/concave envelopes and Tropical switching margins.

/// Tightest bilinear McCormick relaxation bounds [w_lo, w_hi] for w = x * y on [x_l, x_u] x [y_l, y_u].
pub fn mccormick_bilinear(
    x_l: f64,
    x_u: f64,
    y_l: f64,
    y_u: f64,
    x: f64,
    y: f64,
) -> Result<(f64, f64), String> {
    let vals = [x_l, x_u, y_l, y_u, x, y];
    if vals.iter().any(|v| !v.is_finite()) {
        return Err("Non-finite value in mccormick_bilinear".into());
    }
    if x_l > x_u || y_l > y_u {
        return Err("Invalid interval bounds: require x_l <= x_u and y_l <= y_u".into());
    }
    if x < x_l || x > x_u || y < y_l || y > y_u {
        return Err("Point (x, y) lies outside McCormick box [x_l, x_u] x [y_l, y_u]".into());
    }
    let lo1 = x_l * y + x * y_l - x_l * y_l;
    let lo2 = x_u * y + x * y_u - x_u * y_u;
    let hi1 = x_u * y + x * y_l - x_u * y_l;
    let hi2 = x_l * y + x * y_u - x_l * y_u;
    Ok((lo1.max(lo2), hi1.min(hi2)))
}

/// Tropical 4-corner global interval bound for bilinear form x * y over [x_l, x_u] x [y_l, y_u].
pub fn tropical_4corner_bound(
    x_l: f64,
    x_u: f64,
    y_l: f64,
    y_u: f64,
) -> Result<(f64, f64), String> {
    if ![x_l, x_u, y_l, y_u].iter().all(|v| v.is_finite()) || x_l > x_u || y_l > y_u {
        return Err("Invalid bounds in tropical_4corner_bound".into());
    }
    let corners = [x_l * y_l, x_l * y_u, x_u * y_l, x_u * y_u];
    let lo = corners.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Ok((lo, hi))
}

/// Tropical switching margin m_{i, j* -> k} = s_{j*} - s_k (top1 minus top2).
pub fn tropical_switching_margin(scores: &[f64]) -> Result<(usize, usize, f64), String> {
    if scores.len() < 2 {
        return Err("Need at least 2 attention scores for tropical switching margin".into());
    }
    if scores.iter().any(|v| !v.is_finite()) {
        return Err("Non-finite score in tropical_switching_margin".into());
    }
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    let mut second_i = 1usize;
    let mut second_v = f64::NEG_INFINITY;
    for (idx, &val) in scores.iter().enumerate() {
        if val > best_v {
            second_i = best_i;
            second_v = best_v;
            best_i = idx;
            best_v = val;
        } else if val > second_v {
            second_i = idx;
            second_v = val;
        }
    }
    Ok((best_i, second_i, best_v - second_v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mccormick_encloses_exact_product_and_rejects_outside_box() {
        let (lo, hi) = mccormick_bilinear(-2.0, 3.0, -1.5, 2.5, 0.7, 1.1).unwrap();
        let exact = 0.7 * 1.1;
        assert!(lo <= exact + 1e-12 && exact <= hi + 1e-12);
        assert!(mccormick_bilinear(-2.0, 3.0, -1.5, 2.5, 5.0, 1.1).is_err());
        let (c_lo, c_hi) = tropical_4corner_bound(-2.0, 3.0, -1.5, 2.5).unwrap();
        assert!(c_lo <= lo + 1e-12 && hi <= c_hi + 1e-12);
    }

    #[test]
    fn tropical_margin_identifies_top_two() {
        let (b1, b2, m) = tropical_switching_margin(&[0.2, 3.5, 1.1, 3.2]).unwrap();
        assert_eq!((b1, b2), (1, 3));
        assert!((m - 0.3).abs() < 1e-12);
    }
}
