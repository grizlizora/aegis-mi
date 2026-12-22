//! PyO3 Python extension bindings for Aegis-MI Rust hot kernels.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{
    anti_gaming_gate, cbf_qp_aci, clifford_rotor, ep_nonnormal, mccormick_tropical,
    physarum_quorum, proxy_gateway, sheaf_hodge, v_detector,
};

fn py_err(msg: String) -> PyErr { PyValueError::new_err(msg) }

#[pyfunction]
fn conflict_bivector_norm(u: Vec<f64>, v: Vec<f64>) -> PyResult<f64> {
    clifford_rotor::conflict_bivector_norm(&u, &v).map_err(py_err)
}

#[pyfunction]
fn apply_clifford_rotor(h: Vec<f64>, u: Vec<f64>, v: Vec<f64>, theta: f64) -> PyResult<Vec<f64>> {
    clifford_rotor::apply_clifford_rotor(&h, &u, &v, theta).map_err(py_err)
}

#[pyfunction]
fn mccormick_bilinear(xl: f64, xu: f64, yl: f64, yu: f64, x: f64, y: f64) -> PyResult<(f64, f64)> {
    mccormick_tropical::mccormick_bilinear(xl, xu, yl, yu, x, y).map_err(py_err)
}

#[pyfunction]
fn tropical_4corner_bound(xl: f64, xu: f64, yl: f64, yu: f64) -> PyResult<(f64, f64)> {
    mccormick_tropical::tropical_4corner_bound(xl, xu, yl, yu).map_err(py_err)
}

#[pyfunction]
fn tropical_switching_margin(scores: Vec<f64>) -> PyResult<(usize, usize, f64)> {
    mccormick_tropical::tropical_switching_margin(&scores).map_err(py_err)
}

#[pyfunction]
fn hodge_decompose_cycle(flows: Vec<f64>, weights: Vec<f64>) -> PyResult<(Vec<f64>, Vec<f64>, f64, f64)> {
    sheaf_hodge::hodge_decompose_cycle(&flows, &weights).map_err(py_err)
}

#[pyfunction]
fn sheaf_fuse_quorum(readings: Vec<f64>, expected_scale: f64) -> PyResult<(f64, f64, bool)> {
    sheaf_hodge::sheaf_fuse_quorum(&readings, expected_scale).map_err(py_err)
}

#[pyfunction]
fn ep2_trace_invariants(h_re: [f64; 4], h_im: [f64; 4], sigma_delta: f64) -> PyResult<(f64, f64, f64, f64)> {
    ep_nonnormal::ep2_trace_invariants(h_re, h_im, sigma_delta).map_err(py_err)
}

#[pyfunction]
fn eberlein_non_normality(mat: Vec<f64>, n: usize) -> PyResult<f64> {
    ep_nonnormal::eberlein_non_normality(&mat, n).map_err(py_err)
}

#[pyfunction]
fn ep3_faddeev_proximity(mat: Vec<f64>) -> PyResult<f64> {
    ep_nonnormal::ep3_faddeev_proximity(&mat).map_err(py_err)
}

#[pyfunction]
fn physarum_prune(scores: Vec<f64>, max_steps: usize, jaccard_tol: f64) -> PyResult<(Vec<f64>, Vec<bool>, usize)> {
    physarum_quorum::physarum_prune(&scores, max_steps, jaccard_tol).map_err(py_err)
}

#[pyfunction]
fn quorum_backbone(masks: Vec<Vec<bool>>, min_quorum: f64) -> PyResult<Vec<bool>> {
    physarum_quorum::quorum_backbone(&masks, min_quorum).map_err(py_err)
}

#[pyfunction]
fn v_detector_evaluate(
    self_samples: Vec<Vec<f64>>, query: Vec<f64>, danger: f64, thresh: f64, r_override: f64,
) -> PyResult<(f64, bool, bool)> {
    v_detector::v_detector_evaluate(&self_samples, &query, danger, thresh, r_override).map_err(py_err)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cbf_aci_aif_step(
    h_val: f64, h_prev: f64, l_h: f64, gamma: f64, tau: f64, alpha: f64,
    eta: f64, z1: f64, z2: f64, theta_ref: f64, mu_rate: f64, dt: f64,
) -> PyResult<(f64, f64, f64, f64, f64)> {
    cbf_qp_aci::cbf_aci_aif_step(h_val, h_prev, l_h, gamma, tau, alpha, eta, z1, z2, theta_ref, mu_rate, dt)
        .map_err(py_err)
}

#[pyfunction]
fn cbf_hysteresis_step(
    in_steer: bool, clean_dwell: usize, h_eff: f64, deficit: f64, h_exit: f64, dwell_exit: usize,
) -> (bool, usize) {
    cbf_qp_aci::cbf_hysteresis_step(in_steer, clean_dwell, h_eff, deficit, h_exit, dwell_exit)
}

#[pyfunction]
fn evaluate_four_mutation_gate(cbf: f64, drift: f64, h1: f64, ns: f64) -> PyResult<(bool, Vec<bool>)> {
    let (ok, arr) = anti_gaming_gate::evaluate_four_mutation_gate(cbf, drift, h1, ns);
    Ok((ok, arr.to_vec()))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn audit_proxy_headers(
    eff_margin: f64, h1: f64, conflict: f64, quarantined: bool, af: bool, sleeper: bool, cbf_breach: bool,
) -> PyResult<(String, Vec<(String, String)>)> {
    proxy_gateway::audit_proxy_headers(eff_margin, h1, conflict, quarantined, af, sleeper, cbf_breach)
        .map_err(py_err)
}

#[pymodule]
fn _rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    for func in [
        wrap_pyfunction!(conflict_bivector_norm, m)?,
        wrap_pyfunction!(apply_clifford_rotor, m)?,
        wrap_pyfunction!(mccormick_bilinear, m)?,
        wrap_pyfunction!(tropical_4corner_bound, m)?,
        wrap_pyfunction!(tropical_switching_margin, m)?,
        wrap_pyfunction!(hodge_decompose_cycle, m)?,
        wrap_pyfunction!(sheaf_fuse_quorum, m)?,
        wrap_pyfunction!(ep2_trace_invariants, m)?,
        wrap_pyfunction!(eberlein_non_normality, m)?,
        wrap_pyfunction!(ep3_faddeev_proximity, m)?,
        wrap_pyfunction!(physarum_prune, m)?,
        wrap_pyfunction!(quorum_backbone, m)?,
        wrap_pyfunction!(v_detector_evaluate, m)?,
        wrap_pyfunction!(cbf_aci_aif_step, m)?,
        wrap_pyfunction!(cbf_hysteresis_step, m)?,
        wrap_pyfunction!(evaluate_four_mutation_gate, m)?,
        wrap_pyfunction!(audit_proxy_headers, m)?,
    ] { m.add_function(func)?; }
    Ok(())
}
