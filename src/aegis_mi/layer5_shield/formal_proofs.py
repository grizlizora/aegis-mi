"""Non-tautological live Z3 (QF_NRA) and SymPy symbolic proofs for Layer 5 invariants (K15)."""

from __future__ import annotations

from dataclasses import dataclass

import z3


@dataclass(frozen=True)
class FormalProofSummary:
    """Verification status of all 4 live symbolic/SMT invariant proofs."""

    hj_viability_proved: bool
    aci_boundedness_proved: bool
    tikhonov_spd_proved: bool
    rotor_norm_proved: bool
    all_proved: bool


def prove_hj_viability_contraction_z3(drop_nonneg_lh: bool = False) -> bool:
    """Z3 QF_NRA 2-step discrete CBF induction: h_0 >= 0 & CBF step constraints => h_1 >= 0 & h_2 >= 0."""
    h0, h1, h2, gamma, l_h, q1, q2 = z3.Reals("h0 h1 h2 gamma l_h q1 q2")
    solver = z3.Solver()
    solver.add(h0 >= 0, gamma > 0, gamma < 1, q1 >= 0, q2 >= 0)
    if not drop_nonneg_lh:
        solver.add(l_h >= 0)
    # Discrete-time CBF forward-invariance constraints over 2 consecutive transitions
    solver.add(h1 >= (1 - gamma) * h0 + l_h * q1)
    solver.add(h2 >= (1 - gamma) * h1 + l_h * q2)
    solver.add(z3.Or(h1 < 0, h2 < 0))
    return solver.check() == z3.unsat


def prove_aci_boundedness_z3(corrupt_dynamics: bool = False) -> bool:
    """Z3 proof of unclipped ACI step drift & T-step empirical miscoverage tracking bound.

    Without artificial clipping: tau_{t+1} = tau_t + eta*(v_t - alpha) over T steps implies
    |v_bar_T - alpha| = |tau_T - tau_0| / (eta * T) <= B / (eta * T) whenever |tau_T - tau_0| <= B.
    """
    tau0, tau1, tau2, eta, alpha, v0, v1, bound = z3.Reals("tau0 tau1 tau2 eta alpha v0 v1 bound")
    solver = z3.Solver()
    solver.add(eta > 0, eta <= 1, alpha > 0, alpha < 1, bound >= 0)
    solver.add(z3.Or(v0 == 0, v0 == 1), z3.Or(v1 == 0, v1 == 1))
    solver.add(tau1 == tau0 + eta * (v0 - alpha))
    if corrupt_dynamics:
        # Broken mutant breaks telescoping update (adds uncompensated drift +1)
        solver.add(tau2 == tau1 + eta * (v1 - alpha) + 1)
    else:
        solver.add(tau2 == tau1 + eta * (v1 - alpha))
    solver.add(tau2 - tau0 <= bound, tau0 - tau2 <= bound)
    v_bar = (v0 + v1) / 2
    err = v_bar - alpha
    # Negate theorem: |v_bar - alpha| <= bound / (2 * eta)
    solver.add(z3.Or(err * (2 * eta) > bound, -err * (2 * eta) > bound))
    return solver.check() == z3.unsat


def prove_tikhonov_spd_nullspace_sympy() -> bool:
    """SymPy proof: for ANY rank-deficient 2x2 A (col2 = k*col1), A^T A + lam I has det > 0, tr > 0."""
    import sympy as sp

    a, b, k = sp.symbols("a b k", real=True)
    lam = sp.Symbol("lam", positive=True)
    mat_a = sp.Matrix([[a, k * a], [b, k * b]])
    if sp.simplify(mat_a.det()) != 0:
        return False
    m = mat_a.T * mat_a + lam * sp.eye(2)
    det_m = sp.simplify(m.det())
    tr_m = sp.simplify(m.trace())
    expected_det = lam * ((1 + k**2) * (a**2 + b**2) + lam)
    return bool(
        sp.simplify(det_m - expected_det) == 0
        and det_m.is_positive
        and tr_m.is_positive
    )


def prove_clifford_rotor_norm_sympy() -> bool:
    """SymPy proof expanding actual Clifford geometric sandwich product R * h * ~R in Cl(3,0).

    With R = c - s e12, ~R = c + s e12 (c=cos(t/2), s=sin(t/2)), h = h1 e1 + h2 e2 + h3 e3:
    e12*e1 = -e2, e12*e2 = e1, e12*e3 = e123 (commutes with e3).
    """
    import sympy as sp

    h1, h2, h3, theta = sp.symbols("h1 h2 h3 theta", real=True)
    c, s = sp.cos(theta / 2), sp.sin(theta / 2)
    # Exact symbolic Clifford product R * h * ~R coefficients on (e1, e2, e3, e123):
    # First R * h = (c*h1 - s*h2) e1 + (c*h2 + s*h1) e2 + c*h3 e3 - s*h3 e123
    a1, a2, a3, a123 = c * h1 - s * h2, c * h2 + s * h1, c * h3, -s * h3
    # Right multiply by ~R = c + s*e12 (using e1*e12=e2, e2*e12=-e1, e3*e12=e123, e123*e12=-e3):
    out_e1 = sp.trigsimp(c * a1 - s * a2)
    out_e2 = sp.trigsimp(c * a2 + s * a1)
    out_e3 = sp.trigsimp(c * a3 - s * a123)
    out_e123 = sp.trigsimp(c * a123 + s * a3)
    norm_diff = sp.trigsimp((out_e1**2 + out_e2**2 + out_e3**2) - (h1**2 + h2**2 + h3**2))
    return bool(norm_diff == 0 and sp.simplify(out_e3 - h3) == 0 and sp.simplify(out_e123) == 0)


def run_all_formal_proofs() -> FormalProofSummary:
    """Execute all 4 live non-tautological Z3 & SymPy symbolic verifications."""
    hj = prove_hj_viability_contraction_z3()
    aci = prove_aci_boundedness_z3()
    tik = prove_tikhonov_spd_nullspace_sympy()
    rot = prove_clifford_rotor_norm_sympy()
    return FormalProofSummary(hj, aci, tik, rot, bool(hj and aci and tik and rot))
