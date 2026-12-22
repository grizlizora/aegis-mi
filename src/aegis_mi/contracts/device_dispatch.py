"""Cross-hardware dispatch (CPU / CUDA / MPS) and FP32 precision guards (K12, U3)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch


def select_device(preferred: str | None = None) -> torch.device:
    """Select an available PyTorch device with deterministic CPU fallback."""
    if preferred is not None:
        req = preferred.lower().strip()
        if req == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if req == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        if req == "cpu":
            return torch.device("cpu")
        if req not in {"cpu", "cuda", "mps"}:
            raise ValueError(f"Unsupported device request: {preferred!r}")
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@contextmanager
def fp32_context(device: torch.device) -> Iterator[None]:
    """Disable low-precision autocast on CPU/CUDA/MPS for sensitive SVD/Fisher math (U3)."""
    dev_type = device.type if device.type in {"cpu", "cuda", "mps"} else "cpu"
    with torch.autocast(device_type=dev_type, enabled=False):
        yield


def assert_finite_tensor(tensor: torch.Tensor, name: str) -> None:
    """Fail fast on NaN/Inf values at module boundaries (K3, L5)."""
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"Non-finite values detected in tensor {name!r}")


def assert_shape(tensor: torch.Tensor, expected_ndim: int, name: str) -> None:
    """Validate tensor rank contract at module boundaries (K3, U5)."""
    if tensor.ndim != expected_ndim:
        raise ValueError(
            f"Contract violation for {name!r}: expected {expected_ndim}D, got {tuple(tensor.shape)}"
        )


def make_rng(seed: int) -> tuple[np.random.Generator, torch.Generator]:
    """Create isolated deterministic NumPy and PyTorch CPU RNGs (L5, U7)."""
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}")
    np_rng = np.random.default_rng(seed)
    torch_rng = torch.Generator(device="cpu")
    torch_rng.manual_seed(seed)
    return np_rng, torch_rng
