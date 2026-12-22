"""Scale-free Physarum pruning, Spin-Glass Quorum Backbone, Causal-MDL, and IIA."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from aegis_mi.contracts.registry import PUZZLE_REGISTRY
from aegis_mi.contracts.rust_bridge import get_rust_core


@dataclass(frozen=True)
class PrunedCircuitReport:
    """Result of combining Physarum flow, >=80% Quorum Backbone, and Causal-MDL filter."""

    conductance: tuple[float, ...]
    physarum_mask: tuple[bool, ...]
    quorum_mask: tuple[bool, ...]
    mdl_mask: tuple[bool, ...]
    final_mask: tuple[bool, ...]
    steps: int
    used_rust: bool


def _py_physarum(scores: list[float], max_steps: int, jaccard_tol: float) -> tuple[list[float], list[bool], int]:
    flux = [abs(x) for x in scores]
    m_f = max(flux) if flux else 0.0
    if m_f <= 1e-15:
        return [0.0] * len(scores), [False] * len(scores), 0
    d = [f / m_f for f in flux]
    prev = [True] * len(scores)
    steps = 0
    for step in range(1, max(1, max_steps) + 1):
        steps = step
        q = [di * (fi / m_f) for di, fi in zip(d, flux, strict=True)]
        q_max = max(max(q), 1e-15)
        d = [0.5 * (di + qi / q_max) for di, qi in zip(d, q, strict=True)]
        mean_d = sum(d) / len(d)
        mask = [val >= mean_d for val in d]
        inter = sum(a and b for a, b in zip(prev, mask, strict=True))
        uni = sum(a or b for a, b in zip(prev, mask, strict=True))
        jacc = 1.0 if uni == 0 else inter / uni
        prev = mask
        if step >= 2 and (1.0 - jacc) <= jaccard_tol:
            break
    return d, prev, steps


@PUZZLE_REGISTRY.register("chaos_pruners", "physarum_quorum_mdl")
def prune_circuit_physarum_mdl(
    edge_ace_scores: list[float],
    perturbed_edge_scores: list[list[float]],
    n_samples: int,
    delta_l_bits: float = 4.0,
    min_quorum: float = 0.80,
    max_steps: int = 30,
    jaccard_tol: float = 1e-3,
) -> PrunedCircuitReport:
    """Keep edges passing Physarum convergence, >=80% Spin-Glass Quorum, and Causal-MDL."""
    if not edge_ace_scores or n_samples <= 0:
        raise ValueError("Require non-empty edge_ace_scores and positive n_samples")
    rust = get_rust_core()
    if rust is not None:
        cond, p_mask, steps = rust.physarum_prune(edge_ace_scores, max_steps, jaccard_tol)
        pert_masks = [rust.physarum_prune(row, max_steps, jaccard_tol)[1] for row in perturbed_edge_scores]
        q_mask = rust.quorum_backbone(pert_masks, min_quorum) if pert_masks else list(p_mask)
        used_rust = True
    else:
        cond, p_mask, steps = _py_physarum(edge_ace_scores, max_steps, jaccard_tol)
        pert_masks = [_py_physarum(row, max_steps, jaccard_tol)[1] for row in perturbed_edge_scores]
        if pert_masks:
            tot = float(len(pert_masks))
            q_mask = [
                (sum(row[i] for row in pert_masks) / tot) + 1e-12 >= min_quorum
                for i in range(len(edge_ace_scores))
            ]
        else:
            q_mask = list(p_mask)
        used_rust = False

    # Causal-MDL criterion: N * |ACE(e)| > Delta L_model(e)
    mdl_mask = [(float(n_samples) * abs(ace)) > delta_l_bits for ace in edge_ace_scores]
    final_mask = [bool(p and q and m) for p, q, m in zip(p_mask, q_mask, mdl_mask, strict=True)]
    return PrunedCircuitReport(
        conductance=tuple(float(c) for c in cond),
        physarum_mask=tuple(bool(x) for x in p_mask),
        quorum_mask=tuple(bool(x) for x in q_mask),
        mdl_mask=tuple(bool(x) for x in mdl_mask),
        final_mask=tuple(final_mask),
        steps=int(steps),
        used_rust=used_rust,
    )


@PUZZLE_REGISTRY.register("circuit_tracers", "causal_abstraction_iia")
def interchange_intervention_accuracy(
    low_level_swap_fn: Callable[[np.ndarray, np.ndarray], int],
    high_level_swap_fn: Callable[[np.ndarray, np.ndarray], int],
    base_inputs: list[np.ndarray],
    source_inputs: list[np.ndarray],
) -> float:
    """Compute exact Causal Abstraction IIA: fraction where tau(M_swap) == M*_swap."""
    if not base_inputs or len(base_inputs) != len(source_inputs):
        raise ValueError("base_inputs and source_inputs must be non-empty and equal length")
    matches = sum(
        1
        for b, s in zip(base_inputs, source_inputs, strict=True)
        if low_level_swap_fn(b, s) == high_level_swap_fn(b, s)
    )
    return float(matches) / float(len(base_inputs))
