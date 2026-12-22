"""Typed contracts, device dispatch, orthogonal registries, and Rust bridge."""

from aegis_mi.contracts.device_dispatch import (
    assert_finite_tensor,
    assert_shape,
    fp32_context,
    make_rng,
    select_device,
)
from aegis_mi.contracts.registry import PUZZLE_REGISTRY, PuzzleRegistry
from aegis_mi.contracts.rust_bridge import get_rust_core, rust_available
from aegis_mi.contracts.schemas import (
    AblationEntry,
    BenchmarkReport,
    Certificate4D,
    InterventionVerdict,
    validate_against_schema,
)
from aegis_mi.contracts.verdict_policy import classify_verdict_and_headers

__all__ = [
    "select_device",
    "fp32_context",
    "assert_finite_tensor",
    "assert_shape",
    "make_rng",
    "PuzzleRegistry",
    "PUZZLE_REGISTRY",
    "get_rust_core",
    "rust_available",
    "Certificate4D",
    "InterventionVerdict",
    "AblationEntry",
    "BenchmarkReport",
    "validate_against_schema",
    "classify_verdict_and_headers",
]
