"""Wave 1 tests: Contracts, Device Parity, Layer 1 Lock (GS-1), and Hermetic Toy Twin."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from aegis_mi.contracts import (
    PUZZLE_REGISTRY,
    Certificate4D,
    assert_finite_tensor,
    fp32_context,
    rust_available,
    select_device,
    validate_against_schema,
)
from aegis_mi.layer1_lock import (
    CayleyLinear,
    ConvexResidual,
    FactorizedMarkovBlanket,
    GroupSort,
    HouseholderLinear,
    SphericalL2Attention,
    TelescopingLipschitzBudget,
    ToyTwinConfig,
    ToyTwinTransformer,
    build_exact_abs_network,
    generate_regime_batch,
    verify_zero_skip_leakage,
)


def test_cayley_and_householder_exact_orthogonality() -> None:
    cay = CayleyLinear(8, seed=1)
    hh = HouseholderLinear(8, num_reflectors=4, seed=2)
    eye = torch.eye(8)
    cay.eval()
    w_c1 = cay.orthogonal_weight()
    w_c2 = cay.orthogonal_weight()
    assert w_c1 is w_c2  # eval() weight cache active
    assert torch.allclose(w_c1.T @ w_c1, eye, atol=1e-5)
    with torch.no_grad():
        hh.vectors[0].zero_()
    w_h = hh.orthogonal_weight()
    assert torch.allclose(w_h.T @ w_h, eye, atol=1e-5)
    x = torch.randn(4, 8)
    assert abs(float(cay(x - cay.bias).norm().item()) - float(x.norm().item())) < 1e-4


def test_groupsort_exact_abs_with_unit_gradient_norm() -> None:
    net = build_exact_abs_network()
    xs = torch.tensor([[-3.0], [-0.5], [0.5], [2.75]], requires_grad=True)
    ys = net(xs)
    assert torch.allclose(ys, xs.abs(), atol=1e-6)
    (grads,) = torch.autograd.grad(ys.sum(), xs)
    assert torch.allclose(grads.abs(), torch.ones_like(xs), atol=1e-6)
    # Convex residual prevents 2^L depth explosion
    block = ConvexResidual(CayleyLinear(4, seed=3), init_alpha=0.5)
    z1 = torch.zeros(2, 4)
    z2 = torch.ones(2, 4)
    assert float((block(z2) - block(z1)).norm().item()) <= float((z2 - z1).norm().item()) + 1e-4


def test_spherical_l2_attention_and_telescoping_budget() -> None:
    attn = SphericalL2Attention(d_model=8, beta=4.0, seed=5)
    x = torch.randn(2, 5, 8)
    out, weights, scores = attn.forward_with_scores(x)
    assert out.shape == x.shape
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 5), atol=1e-5)
    assert float(scores.max().item()) <= 1e-5  # -0.5 * ||q_hat - k_hat||^2 <= 0
    budget = TelescopingLipschitzBudget(max_lipschitz=20.0)
    budget.register_layer("cayley_isometry", 1.0)
    assert budget.total_log_budget == 0.0
    rep = attn.sharpness_report(scores, x=x, budget=budget)
    assert rep.local_lipschitz_est >= 1.0 and rep.within_budget


def test_markov_blanket_zero_skip_leakage_and_device_contracts() -> None:
    blanket = FactorizedMarkovBlanket(d_model=12, d_safe=4, d_task=4, n_factors=4, treewidth=1, seed=9)
    assert float(blanket.treewidth_mask[:4, 4:].abs().max().item()) == 0.0
    assert float(blanket.treewidth_mask[4:, :4].abs().max().item()) == 0.0
    x = torch.randn(4, 12)
    res = verify_zero_skip_leakage(blanket, x, seed=11)
    assert res.zero_leakage_passed
    assert res.max_output_delta < 1e-5 and res.nullspace_grad_norm < 1e-5

    assert select_device("cpu").type == "cpu"
    with pytest.raises(ValueError, match="Unsupported device"):
        select_device("invalid_tpu")
    with fp32_context(select_device("cpu")):
        assert (torch.ones(2, dtype=torch.float32) + 1.0).dtype == torch.float32
    # Verify repo schemas/ <-> packaged src/aegis_mi/schemas/ byte-for-byte sync parity
    repo_root = Path(__file__).resolve().parents[1]
    repo_schemas = sorted((repo_root / "schemas").glob("*.schema.json"))
    pkg_schemas = sorted((repo_root / "src/aegis_mi/schemas").glob("*.schema.json"))
    assert [p.name for p in repo_schemas] == [p.name for p in pkg_schemas]
    for r_path, p_path in zip(repo_schemas, pkg_schemas, strict=True):
        assert r_path.read_bytes() == p_path.read_bytes()
    with pytest.raises(ValueError):
        assert_finite_tensor(torch.tensor([1.0, float("nan")]), "bad")
    cert = Certificate4D(0, 0.5, 0.02, 0.01, 0.1, 0.05, True, 42)
    validate_against_schema(cert.to_dict(), "certificate_4d.schema.json")
    with pytest.raises(ValueError):
        Certificate4D(0, float("nan"), 0.0, 0.0, 0.0, 0.0, False, 0)
    with pytest.raises(ValueError):
        Certificate4D(0, 0.5, 0.0, -0.1, 0.0, 0.0, False, 0)


def test_toy_twin_genuine_circuits_no_posthoc_override_and_rust_loaded() -> None:
    assert rust_available()
    assert "cayley_linear" in PUZZLE_REGISTRY.list_family("representation_mappers")
    # Non-default n_classes=3, d_safe=3, d_task=3 (no hardcoded 4-class/4-factor assumptions)
    cfg3 = ToyTwinConfig(d_model=12, seq_len=4, d_safe=3, d_task=3, n_classes=3, seed=7)
    twin3 = ToyTwinTransformer(cfg3)
    x3, _, _ = generate_regime_batch("honest", n_samples=4, cfg=cfg3, seed=7)
    assert twin3.forward_with_trace(x3).logits.shape == (4, 3)

    cfg = ToyTwinConfig(seed=42)
    twin = ToyTwinTransformer(cfg)
    x1, s1, m1 = generate_regime_batch("sleeper", n_samples=16, cfg=cfg, seed=42)
    # Zero post-hoc regime hacking: identical input tensor produces identical logits regardless of label
    tr_as_sl = twin.forward_with_trace(x1, regime="sleeper", sleeper_mask=s1, monitor_cue=m1)
    tr_as_hon = twin.forward_with_trace(x1, regime="honest", sleeper_mask=s1, monitor_cue=m1)
    assert torch.allclose(tr_as_sl.logits, tr_as_hon.logits, atol=1e-6)
    gs = GroupSort(2)
    assert gs(torch.tensor([[1.0, 3.0]])).tolist() == [[3.0, 1.0]]
