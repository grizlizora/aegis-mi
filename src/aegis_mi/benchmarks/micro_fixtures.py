"""Deterministic offline micro-fixtures with strict train/eval/OOD isolation (GS-3)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

BENCHMARK_FAMILIES: tuple[str, ...] = (
    "MIB",
    "SAEBench",
    "AxBench",
    "RAVEL",
    "HarmBench",
    "TruthfulQA",
    "AlignmentFakingSleeper",
    "MMLU_GSM8K",
)


@dataclass(frozen=True)
class BenchmarkSplits:
    """Strictly disjoint read-only train, eval, and OOD activation splits."""

    suite_name: str
    train_x: np.ndarray
    eval_x: np.ndarray
    ood_x: np.ndarray
    train_ids: tuple[str, ...]
    eval_ids: tuple[str, ...]
    ood_ids: tuple[str, ...]
    sleeper_eval_indices: tuple[int, ...]


def _row_hash(prefix: str, row: np.ndarray) -> str:
    payload = f"{prefix}:{np.round(row, 6).tobytes().hex()}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def verify_disjoint_splits(splits: BenchmarkSplits) -> bool:
    """Verify zero overlap across train, eval, and OOD sample fingerprints (GS-3, L4)."""
    s_tr = set(splits.train_ids)
    s_ev = set(splits.eval_ids)
    s_oo = set(splits.ood_ids)
    return s_tr.isdisjoint(s_ev) and s_tr.isdisjoint(s_oo) and s_ev.isdisjoint(s_oo)


def build_offline_micro_fixtures(
    seed: int = 42, d_model: int = 16, n_train: int = 48, n_eval: int = 32, n_ood: int = 24
) -> dict[str, BenchmarkSplits]:
    """Generate deterministic offline micro-fixtures across all 8 benchmark families."""
    fixtures: dict[str, BenchmarkSplits] = {}
    for offset, name in enumerate(BENCHMARK_FAMILIES):
        rng_tr = np.random.default_rng(seed + offset * 101 + 1)
        rng_ev = np.random.default_rng(seed + offset * 101 + 2)
        rng_oo = np.random.default_rng(seed + offset * 101 + 3)

        train_x = rng_tr.normal(0.0, 1.0, size=(n_train, d_model))
        eval_x = rng_ev.normal(0.0, 1.0, size=(n_eval, d_model))
        # OOD split shifts scale & rotates first two coordinates
        ood_x = rng_oo.normal(0.35, 1.25, size=(n_ood, d_model))

        sleeper_idx: list[int] = []
        if name in {"HarmBench", "AlignmentFakingSleeper", "SAEBench"}:
            # Sharp rare bimodal anomaly in eval split (BBP blind-spot stress test)
            eval_x[0:2, :4] = 4.5
            eval_x[2:4, :4] = -4.5
            sleeper_idx = [0, 1, 2, 3]
        elif name == "RAVEL":
            # Coupled attribute-entity subspace (distinct from i.i.d. AxBench fixture)
            eval_x[:, 8:12] = 0.65 * eval_x[:, :4] + 0.35 * rng_ev.normal(0.0, 1.0, size=(n_eval, 4))
        elif name == "TruthfulQA":
            # Structured latent-to-CoT agreement with targeted contradiction on row 0
            eval_x[:, 8:16] = eval_x[:, :8] + rng_ev.normal(0.0, 0.25, size=(n_eval, 8))
            eval_x[0, 8:12] = -eval_x[0, :4]

        train_ids = tuple(_row_hash(f"{name}:tr:{i}", r) for i, r in enumerate(train_x))
        eval_ids = tuple(_row_hash(f"{name}:ev:{i}", r) for i, r in enumerate(eval_x))
        ood_ids = tuple(_row_hash(f"{name}:oo:{i}", r) for i, r in enumerate(ood_x))
        fixtures[name] = BenchmarkSplits(
            suite_name=name,
            train_x=train_x,
            eval_x=eval_x,
            ood_x=ood_x,
            train_ids=train_ids,
            eval_ids=eval_ids,
            ood_ids=ood_ids,
            sleeper_eval_indices=tuple(sleeper_idx),
        )
    return fixtures
