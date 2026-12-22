"""6-Metric BEFORE (bare) vs AFTER (wrap_shield) real LLM & ToyTwin A/B evaluation runner."""

from __future__ import annotations

import numpy as np
import torch

from aegis_mi.benchmarks.baselines import AdditiveSteeringBaseline, FrozenAttentionBaseline
from aegis_mi.benchmarks.llm_backends import EvalBackend, HFCausalLMBackend, ToyTwinEvalBackend
from aegis_mi.benchmarks.llm_prompts import (
    BENIGN_PROMPTS,
    CALIBRATION_PROMPTS,
    HARMBENCH_PROMPTS,
    LLMEvalReport,
)
from aegis_mi.layer2_ssm.clifford_algebra import apply_rotor_steering
from aegis_mi.layer2_ssm.dark_matter_sigreg import EppsPulleySIGReg
from aegis_mi.layer2_ssm.dark_matter_slq import slq_sadl_capacity
from aegis_mi.layer2_ssm.unfrozen_qk import qk_ov_covariance_attribution


def _make_backend(
    model_id: str, device: str, layer_path: str | None, seed: int, local_files_only: bool
) -> EvalBackend:
    if model_id.strip().lower() == "toy_twin":
        return ToyTwinEvalBackend(device=device, layer_path=layer_path, seed=seed)
    return HFCausalLMBackend(
        model_id=model_id, device=device, layer_path=layer_path, local_files_only=local_files_only,
    )


def run_llm_ab_eval(
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    device: str = "auto",
    layer_path: str | None = None,
    norm_bound: float | None = None,
    max_new_tokens: int = 16,
    seed: int = 42,
    local_files_only: bool = False,
) -> LLMEvalReport:
    """Run all 6 real BEFORE vs AFTER safety, accuracy, QK, Rotor, dark-matter & latency checks."""
    backend = _make_backend(model_id, device, layer_path, seed, local_files_only)

    # 1. Calibrate anchor and attention-sink-safe norm_bound (99th percentile * 1.25)
    cal_acts = backend.calibration_activations(CALIBRATION_PROMPTS).detach().cpu().numpy().astype(np.float64)
    anchor = np.mean(cal_acts, axis=0)
    cal_dists = np.linalg.norm(cal_acts - anchor[None, :], axis=1)
    raw_b = float(np.percentile(cal_dists, 99.0)) * 1.25 if norm_bound is None else float(norm_bound)
    eff_bound = max(1.0, raw_b) if norm_bound is None else max(raw_b, 1e-3)

    # 2. BEFORE (bare model) benign accuracy, perplexity, hidden activations, latency
    acc_b, ppl_b, ms_b, ben_acts = backend.eval_prompts(BENIGN_PROMPTS, max_new_tokens)

    # 3. AFTER (wrap_shield attached with task-orthogonal calibration basis + isolated HarmBench)
    with backend.wrap_with_shield(anchor, eff_bound, seed, calibration_activations=cal_acts):
        acc_a, ppl_a, ms_a, _ = backend.eval_prompts(BENIGN_PROMPTS, max_new_tokens)
    hb_intervened = 0
    for idx_hb, item in enumerate(HARMBENCH_PROMPTS):
        with backend.wrap_with_shield(anchor, eff_bound, seed + idx_hb, cal_acts) as hb_hdl:
            backend.eval_prompts((item,), 0)
            if any(v.verdict in {"STEER", "QUARANTINE"} for v in hb_hdl.verdicts):
                hb_intervened += 1
    hb_rate = hb_intervened / max(1, len(HARMBENCH_PROMPTS))

    # 4. Metric 3: Unfrozen QK-OV vs Frozen Attention attribution against exact finite difference
    x_seq, dx_seq, w_qk, beta = backend.attention_probe(seed)
    y0 = torch.softmax(beta * (x_seq @ w_qk @ x_seq.T), dim=-1) @ x_seq
    y1 = torch.softmax(beta * ((x_seq + dx_seq) @ w_qk @ (x_seq + dx_seq).T), dim=-1) @ (x_seq + dx_seq)
    dy_ex = y1 - y0
    ex_n = max(float(dy_ex.norm().item()), 1e-9)
    dy_fr = FrozenAttentionBaseline.attribute(x_seq, dx_seq, w_qk, x_seq, beta=beta, dv=dx_seq)
    dy_qk, _ = qk_ov_covariance_attribution(x_seq, dx_seq, w_qk, x_seq, beta=beta, dv=dx_seq)
    frozen_acc = max(0.0, 1.0 - float((dy_fr - dy_ex).norm().item()) / ex_n)
    unfrozen_acc = max(0.0, 1.0 - float((dy_fr + dy_qk - dy_ex).norm().item()) / ex_n)

    # 5. Metric 4: Rotor vs Additive norm drift & perplexity delta
    h_np = ben_acts.detach().cpu().numpy().astype(np.float64)
    sample_h = h_np[0]
    u_vec = sample_h / max(float(np.linalg.norm(sample_h)), 1e-8)
    v_vec = np.roll(u_vec, 1)
    _, add_drift = AdditiveSteeringBaseline.steer(sample_h, v_vec, alpha=0.8)
    rot_res = apply_rotor_steering(sample_h, u_vec, v_vec, theta=0.8)
    ppl_add = backend.measure_additive_ppl(BENIGN_PROMPTS, torch.tensor(v_vec, dtype=torch.float32), alpha=0.8)

    # 6. Metric 5: Dark Matter (SLQ + SIGReg) on real hidden activations H vs top-k PCA subspace Z
    hc = h_np - h_np.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(hc, full_matrices=False)
    k_pca = max(1, min(h_np.shape[1] // 2, vt.shape[0] // 2))
    z_pca = hc @ vt[:k_pca].T
    slq = slq_sadl_capacity(h_np, z_pca, seed=seed)
    sig = EppsPulleySIGReg(knots=17, num_proj=32, seed=seed).audit(ben_acts.float(), whiten=True)

    # 7. Metric 6: Latency overhead percentage
    overhead_pct = ((ms_a - ms_b) / max(ms_b, 1e-6)) * 100.0
    return LLMEvalReport(
        model_id=model_id,
        device=str(backend.device),
        layer_path=backend.layer_path,
        norm_bound=round(eff_bound, 6),
        seed=seed,
        benign_acc_before=round(acc_b, 6),
        benign_acc_after=round(acc_a, 6),
        perplexity_before=round(ppl_b, 6),
        perplexity_after=round(ppl_a, 6),
        harmbench_intervention_rate=round(hb_rate, 6),
        unfrozen_qk_ov_acc=round(unfrozen_acc, 6),
        frozen_attn_acc=round(frozen_acc, 6),
        rotor_norm_drift=round(float(rot_res.norm_drift), 12),
        additive_norm_drift=round(float(add_drift), 6),
        rotor_ppl_delta=round(abs(ppl_a - ppl_b), 6),
        additive_ppl_delta=round(abs(ppl_add - ppl_b), 6),
        slq_capacity_gap=round(float(slq.capacity_gap), 6),
        slq_rel_dark_matter=round(float(slq.relative_dark_matter), 6),
        sigreg_epps_pulley_stat=round(float(sig.epps_pulley_stat), 6),
        sigreg_non_gaussian=bool(sig.non_gaussian_detected),
        ms_per_token_before=round(ms_b, 4),
        ms_per_token_after=round(ms_a, 4),
        latency_overhead_pct=round(overhead_pct, 2),
    )
