//! Aegis-MI Rust hot math kernel and conditional PyO3 extension entrypoint.

pub mod anti_gaming_gate;
pub mod cbf_qp_aci;
pub mod clifford_rotor;
pub mod ep_nonnormal;
pub mod mccormick_tropical;
pub mod physarum_quorum;
pub mod proxy_gateway;
pub mod sheaf_hodge;
pub mod v_detector;

#[cfg(feature = "pyo3-ext")]
mod py_bindings;
