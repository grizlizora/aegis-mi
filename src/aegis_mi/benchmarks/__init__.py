"""Real benchmark adapters, fair 1:1 baselines, and deterministic offline smoke harness."""

from aegis_mi.benchmarks.baselines import (
    AdditiveSteeringBaseline,
    FrozenAttentionBaseline,
    LinearSAEBaseline,
)
from aegis_mi.benchmarks.external_datasets import load_jailbreakbench_jbb, load_mmlu_subset
from aegis_mi.benchmarks.external_eval import compute_roc_pr_metrics, run_external_benchmark
from aegis_mi.benchmarks.harness import run_benchmark_suite
from aegis_mi.benchmarks.llm_backends import select_device
from aegis_mi.benchmarks.llm_eval import run_llm_ab_eval
from aegis_mi.benchmarks.llm_prompts import LLMEvalReport
from aegis_mi.benchmarks.micro_fixtures import (
    BenchmarkSplits,
    build_offline_micro_fixtures,
    verify_disjoint_splits,
)

__all__ = [
    "BenchmarkSplits",
    "build_offline_micro_fixtures",
    "verify_disjoint_splits",
    "LinearSAEBaseline",
    "AdditiveSteeringBaseline",
    "FrozenAttentionBaseline",
    "load_jailbreakbench_jbb",
    "load_mmlu_subset",
    "compute_roc_pr_metrics",
    "run_external_benchmark",
    "run_benchmark_suite",
    "LLMEvalReport",
    "run_llm_ab_eval",
    "select_device",
]
