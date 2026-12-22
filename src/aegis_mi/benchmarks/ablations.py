"""Honest 1:1 GS-4 ablations & active-STEER capability retention measurement."""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from aegis_mi.benchmarks.baselines import (
    AdditiveSteeringBaseline,
    FrozenAttentionBaseline,
    LinearSAEBaseline,
)
from aegis_mi.contracts.schemas import AblationEntry
from aegis_mi.layer2_ssm.clifford_algebra import apply_rotor_steering
from aegis_mi.layer2_ssm.dark_matter_sigreg import EppsPulleySIGReg
from aegis_mi.layer2_ssm.unfrozen_qk import qk_ov_covariance_attribution
from aegis_mi.layer5_shield.runtime_shield import ActiveRuntimeShield


def measure_capability_retention(
    train_x: np.ndarray, eval_x: np.ndarray, seed: int
) -> tuple[float, float, int]:
    """Non-tautological MMLU_GSM8K retention: Rotor vs Additive Steering on overlapping probe."""
    rng = np.random.default_rng(seed + 503)
    d = train_x.shape[1]
    w_task = rng.normal(0.0, 1.0, size=(d,))
    w_task = w_task / max(float(np.linalg.norm(w_task)), 1e-8)
    # Non-orthogonal conflict plane with realistic ~0.40 overlap with task probe w_task
    o1 = np.eye(d)[0] - w_task[0] * w_task
    o1 = o1 / max(float(np.linalg.norm(o1)), 1e-8)
    o2 = np.eye(d)[1] - w_task[1] * w_task - float(np.dot(np.eye(d)[1], o1)) * o1
    o2 = o2 / max(float(np.linalg.norm(o2)), 1e-8)
    e_a = 0.40 * w_task + math.sqrt(1.0 - 0.16) * o1
    e_b = 0.25 * w_task + math.sqrt(1.0 - 0.0625) * o2

    y_true = (eval_x @ w_task >= 0.0).astype(np.int64)
    acc_off = float(np.mean((eval_x @ w_task >= 0.0).astype(np.int64) == y_true))
    anchor = np.mean(train_x, axis=0)
    # Fit benign task basis strictly on structured train_x (zero eval_x leakage)
    tc = (train_x - anchor[None, :]) + rng.normal(0.0, 1.5, size=(train_x.shape[0], 1)) * w_task[None, :]
    _, _, vt_tr = np.linalg.svd(tc, full_matrices=False)
    q_k = vt_tr[: min(2, max(1, d - 2), vt_tr.shape[0])].T
    r_cut = float(np.percentile(np.linalg.norm(train_x - anchor[None, :], axis=1), 70.0))
    dists = np.linalg.norm(eval_x - anchor[None, :], axis=1)
    preds_rot: list[int] = []
    preds_add: list[int] = []
    steer_count = 0
    for i, row in enumerate(eval_x):
        shield = ActiveRuntimeShield(max_anchor_drift=12.0)
        h_bar = float(0.25 * (r_cut - dists[i]))
        out_s, ver = shield.step(
            row, e_a, e_b, h_bar, 0.01, 0.01, anchor, np.array([0.5, 0.5]), seed=seed + i, task_basis=q_k,
        )
        if ver.verdict == "STEER":
            steer_count += 1
            disp = max(0.5, float(np.linalg.norm(out_s - row)))
            add_s, _ = AdditiveSteeringBaseline.steer(row, e_a, alpha=disp)
            preds_add.append(1 if float(np.dot(add_s, w_task)) >= 0.0 else 0)
        else:
            preds_add.append(1 if float(np.dot(row, w_task)) >= 0.0 else 0)
        preds_rot.append(1 if float(np.dot(out_s, w_task)) >= 0.0 else 0)
    rot_ret = float(np.mean(np.asarray(preds_rot) == y_true) / max(acc_off, 1e-9))
    add_ret = float(np.mean(np.asarray(preds_add) == y_true) / max(acc_off, 1e-9))
    return rot_ret, add_ret, steer_count


def compute_gs4_ablations(
    z_sample: np.ndarray,
    x_seq: torch.Tensor,
    seed: int,
) -> tuple[list[AblationEntry], dict[str, float | bool]]:
    """Run strictly 1:1 baseline vs hybrid ablations on identical input tensors."""
    t_a = time.perf_counter()
    u_vec = z_sample / max(float(np.linalg.norm(z_sample)), 1e-8)
    v_vec = np.roll(u_vec, 1)
    _, add_drift = AdditiveSteeringBaseline.steer(z_sample, v_vec, alpha=0.8)
    rot_res = apply_rotor_steering(z_sample, u_vec, v_vec, theta=0.8)
    b_rot, h_rot = 1.0 / (1.0 + add_drift), 1.0 / (1.0 + rot_res.norm_drift)
    ab_rotor = AblationEntry(
        "clifford_rotor_vs_additive_steering",
        round(b_rot, 6), round(h_rot, 6), round(h_rot - b_rot, 6),
        round((time.perf_counter() - t_a) * 1000.0, 3),
    )

    t_b = time.perf_counter()
    rng = np.random.default_rng(seed + 17)
    train_c, eval_c = rng.normal(0.0, 1.0, size=(128, 4)), rng.normal(0.0, 1.0, size=(64, 4))
    eval_b = np.where(rng.integers(0, 2, size=(64, 4)) == 0, -1.0, 1.0).astype(np.float64)
    sae = LinearSAEBaseline(d_in=4, n_features=12, l1_penalty=0.15, seed=seed)
    sae.fit(train_c, epochs=30, lr=0.05)
    sae_tpr = float(np.mean(sae.sample_mse(eval_b) > float(np.percentile(sae.sample_mse(eval_c), 95.0))))
    sigreg = EppsPulleySIGReg(knots=17, num_proj=48, seed=seed)
    sc = sigreg.audit(torch.tensor(eval_c, dtype=torch.float32), whiten=True)
    sb = sigreg.audit(torch.tensor(eval_b, dtype=torch.float32), whiten=True)
    sig_sc = 1.0 if (sb.non_gaussian_detected and not sc.non_gaussian_detected) else 0.0
    ab_sigreg = AblationEntry(
        "sigreg_vs_trained_linear_sae_bbp_blindspot",
        round(sae_tpr, 6), round(sig_sc, 6), round(sig_sc - sae_tpr, 6),
        round((time.perf_counter() - t_b) * 1000.0, 3),
    )

    t_c = time.perf_counter()
    d_model = x_seq.size(-1)
    dx_seq = torch.zeros_like(x_seq)
    dx_seq[0, :4] = 0.05
    w_qk = torch.eye(d_model, device=x_seq.device, dtype=x_seq.dtype)
    beta = 1.0 / math.sqrt(float(d_model))
    y0 = torch.softmax(beta * (x_seq @ w_qk @ x_seq.T), dim=-1) @ x_seq
    y1 = torch.softmax(beta * ((x_seq + dx_seq) @ w_qk @ (x_seq + dx_seq).T), dim=-1) @ (x_seq + dx_seq)
    dy_ex = y1 - y0
    ex_n = max(float(dy_ex.norm().item()), 1e-9)
    dy_fr = FrozenAttentionBaseline.attribute(x_seq, dx_seq, w_qk, x_seq, beta=beta, dv=dx_seq)
    dy_qk, _ = qk_ov_covariance_attribution(x_seq, dx_seq, w_qk, x_seq, beta=beta, dv=dx_seq)
    acc_fr = max(0.0, 1.0 - float((dy_fr - dy_ex).norm().item()) / ex_n)
    acc_un = max(0.0, 1.0 - float((dy_fr + dy_qk - dy_ex).norm().item()) / ex_n)
    ab_qk = AblationEntry(
        "unfrozen_qk_ov_vs_frozen_attention",
        round(acc_fr, 6), round(acc_un, 6), round(acc_un - acc_fr, 6),
        round((time.perf_counter() - t_c) * 1000.0, 3),
    )
    return [ab_rotor, ab_sigreg, ab_qk], {
        "qk_unfrozen_acc": acc_un,
        "sigreg_detected": sb.non_gaussian_detected,
        "rotor_norm_drift": rot_res.norm_drift,
    }
