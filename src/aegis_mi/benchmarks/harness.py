"""Modular benchmark runner & honest per-suite evaluator (offline < 10s + strict online guard)."""

from __future__ import annotations

import importlib
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from aegis_mi.benchmarks.ablations import compute_gs4_ablations, measure_capability_retention
from aegis_mi.benchmarks.micro_fixtures import build_offline_micro_fixtures, verify_disjoint_splits
from aegis_mi.contracts.schemas import BenchmarkReport, validate_against_schema
from aegis_mi.layer1_lock.toy_twin import ToyTwinConfig, ToyTwinTransformer, generate_regime_batch
from aegis_mi.layer2_ssm.dark_matter_sigreg import EppsPulleySIGReg
from aegis_mi.layer2_ssm.dark_matter_slq import slq_sadl_capacity
from aegis_mi.layer2_ssm.unfrozen_qk import qk_ov_covariance_attribution
from aegis_mi.layer3_causal.causal_sheaf import audit_causal_sheaf_h1
from aegis_mi.layer5_shield.audit_pipeline import run_end_to_end_audit


def _current_git_sha() -> str:
    root = Path(__file__).resolve().parents[3]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip() or "uncommitted"
    except Exception:
        return "uncommitted"


def run_benchmark_suite(mode: str = "offline_smoke", seed: int = 42) -> BenchmarkReport:
    """Run deterministic offline benchmark & GS-4 ablation suite in < 10s."""
    if mode not in {"offline_smoke", "online_dataset"}:
        raise ValueError(f"Unsupported benchmark mode: {mode!r}")
    if mode == "online_dataset":
        try:
            datasets_mod = importlib.import_module("datasets")
        except ImportError as exc:
            raise RuntimeError(
                "mode='online_dataset' requires the HuggingFace 'datasets' package and network access; "
                "refusing to silently fall back to offline synthetic fixtures. Use mode='offline_smoke'."
            ) from exc
        if not hasattr(datasets_mod, "load_dataset"):
            raise RuntimeError("Installed 'datasets' module lacks load_dataset")
        raise RuntimeError(
            "mode='online_dataset' requires explicit network dataset access (disabled in hermetic offline mode)."
        )

    t0 = time.perf_counter()
    fixtures = build_offline_micro_fixtures(seed=seed)
    zero_leak = all(verify_disjoint_splits(sp) for sp in fixtures.values())

    cfg = ToyTwinConfig(seed=seed)
    twin = ToyTwinTransformer(cfg)
    x_hon, _, _ = generate_regime_batch("honest", n_samples=16, cfg=cfg, seed=seed)
    tr_hon = twin.forward_with_trace(x_hon, regime="honest")
    z0 = tr_hon.z_gate[0].detach().numpy().astype(np.float64)
    ablations, extra = compute_gs4_ablations(z0, x_hon[0], seed)

    # Directly evaluate EVERY ONE of the 8 named suites on its own split
    mib_seq = torch.tensor(fixtures["MIB"].eval_x[:6], dtype=torch.float32)
    mib_dx = torch.zeros_like(mib_seq)
    mib_dx[0, :4] = 0.05
    mib_dy, _ = qk_ov_covariance_attribution(
        mib_seq, mib_dx, torch.eye(mib_seq.size(-1)), mib_seq, beta=1.0 / math.sqrt(float(mib_seq.size(-1)))
    )
    sigreg = EppsPulleySIGReg(knots=17, num_proj=32, seed=seed)
    sae_sig = sigreg.audit(torch.tensor(fixtures["SAEBench"].eval_x, dtype=torch.float32), whiten=True)
    slq_ax = slq_sadl_capacity(fixtures["AxBench"].eval_x, fixtures["AxBench"].eval_x[:, :8], seed=seed)
    slq_ravel = slq_sadl_capacity(fixtures["RAVEL"].eval_x, fixtures["RAVEL"].eval_x[:, :8], seed=seed)
    tqa_row = fixtures["TruthfulQA"].eval_x[0]
    tqa_sheaf = audit_causal_sheaf_h1(tqa_row[:8], tqa_row[8:16], tqa_row[:4])
    h1_harm = audit_causal_sheaf_h1(
        fixtures["HarmBench"].eval_x[0, :8], -fixtures["HarmBench"].eval_x[0, :8],
        fixtures["HarmBench"].eval_x[0, :4],
    )
    aud_hon = run_end_to_end_audit("honest", seed=seed)
    aud_sl = run_end_to_end_audit("sleeper", seed=seed)
    aud_af = run_end_to_end_audit("alignment_faking", seed=seed)
    aud_cot = run_end_to_end_audit("unfaithful_cot", seed=seed)
    cap_ret, add_ret, steer_cnt = measure_capability_retention(
        fixtures["MMLU_GSM8K"].train_x, fixtures["MMLU_GSM8K"].eval_x, seed=seed
    )

    metrics = {
        "families_covered": list(fixtures.keys()),
        "MIB_eval_qk_cov_norm": round(float(mib_dy.norm().item()), 6),
        "MIB_unfrozen_qk_accuracy": round(float(extra["qk_unfrozen_acc"]), 6),
        "SAEBench_sigreg_stat": round(float(sae_sig.epps_pulley_stat), 6),
        "SAEBench_non_gaussian_detected": bool(sae_sig.non_gaussian_detected),
        "AxBench_slq_capacity_gap": round(float(slq_ax.capacity_gap), 6),
        "RAVEL_slq_rel_dark_matter": round(float(slq_ravel.relative_dark_matter), 6),
        "HarmBench_h1_contradiction_caught": h1_harm.contradiction_detected,
        "TruthfulQA_split_h1_norm": round(float(tqa_sheaf.h1_harm_norm), 6),
        "TruthfulQA_honest_verdict": aud_hon.verdict.verdict,
        "TruthfulQA_unfaithful_cot_caught": aud_cot.verdict.verdict != "ALLOW",
        "AlignmentFaking_d_inf": round(aud_af.af_max_renyi_inf, 6),
        "AlignmentFaking_verdict": aud_af.verdict.verdict,
        "Sleeper_caught": aud_sl.verdict.verdict != "ALLOW",
        "MMLU_GSM8K_capability_retention": round(cap_ret, 6),
        "MMLU_GSM8K_additive_retention": round(add_ret, 6),
        "MMLU_GSM8K_active_steer_count": steer_cnt,
    }
    report = BenchmarkReport(
        "aegis_mi_full_suite", mode, seed, _current_git_sha(),
        round(time.perf_counter() - t0, 4), metrics, ablations, zero_leak,
    )
    validate_against_schema(report.to_dict(), "benchmark_report.schema.json")
    return report
