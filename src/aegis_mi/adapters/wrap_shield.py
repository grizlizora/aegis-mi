"""GPU-native white-box wrap_shield(model) hook with single-sync fast path & live User I/O."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from aegis_mi.adapters import gpu_shield_ops as _g
from aegis_mi.adapters.directional_barrier import DirectionalSafetyBarrier, directional_cbf_margin
from aegis_mi.adapters.immune_coreset import _CacheVal
from aegis_mi.adapters.layer_resolver import resolve_target_module
from aegis_mi.adapters.otel_exporter import OTelGenAIExporter
from aegis_mi.adapters.sheaf_io import extract_sheaf_hidden, replace_sheaf_hidden
from aegis_mi.adapters.shield_handle import ShieldedModelHandle
from aegis_mi.contracts.schemas import InterventionVerdict
from aegis_mi.layer2_ssm.dark_matter_sigreg import EppsPulleySIGReg
from aegis_mi.layer5_shield.runtime_shield import ActiveRuntimeShield

__all__ = ["ShieldedModelHandle", "wrap_shield"]


def wrap_shield(
    model: nn.Module, shield: ActiveRuntimeShield | None = None, layer_path: str | None = None,
    anchor_state: np.ndarray | None = None, norm_bound: float = 3.5, seed: int = 0,
    calibration_activations: torch.Tensor | np.ndarray | None = None,
    on_verdict: Callable[[InterventionVerdict], None] | None = None,
    otel: OTelGenAIExporter | None = None, model_name: str = "shielded-llm",
    max_verdict_history: int | None = 4096, safety_barrier: DirectionalSafetyBarrier | None = None,
) -> ShieldedModelHandle:
    """Attach a GPU-native Layer 5 ActiveRuntimeShield hook (single-sync ALLOW fast path)."""
    active_shield = ActiveRuntimeShield() if shield is None else shield
    target = resolve_target_module(model, layer_path)
    cache: dict[tuple[torch.device, torch.dtype], _CacheVal] = {}
    cal_ref: list[Any] = [calibration_activations, anchor_state]
    sigreg, handle_box = EppsPulleySIGReg(knots=17, num_proj=24, seed=seed), list[ShieldedModelHandle]()

    def _forward_hook(_mod: nn.Module, _inp: tuple[Any, ...], output: Any) -> Any:
        tensor, out_kind = extract_sheaf_hidden(output)
        if tensor is None or tensor.numel() == 0:
            return output
        is_3d = tensor.ndim == 3
        seq_len = int(tensor.size(1)) if is_3d else 1
        if is_3d and seq_len > 1:
            active_shield.reset_trajectory()
        orig_shape, dev = tensor.shape, tensor.device
        wd = torch.float64 if dev.type == "cpu" else torch.float32
        flat = tensor.detach().to(dtype=wd).reshape(-1, tensor.size(-1))
        anc_t, self_pts_t, v_rad, basis_t, proto_gate, anc_norm, orth_p95 = _g.ensure_device_cache(
            cache, flat, cal_ref[1], norm_bound, seed, cal_ref[0],
        )
        h_bar, d_eff, ref_p, rev_d, corr_h, lp_h, h_norms, b_rad = _g.compute_fast_gate(
            flat, anc_t, norm_bound, anc_norm, proto_gate, basis_t, orth_p95, seq_len if is_3d else 1,
        )
        if safety_barrier is not None:
            h_bar = torch.minimum(h_bar, directional_cbf_margin(flat, seq_len, safety_barrier))
        s, tw = active_shield, active_shield.tripwire
        h_req_base = s.l_h * s.tau
        h_req = h_req_base if is_3d else max(h_req_base, (1.0 - s.gamma) * max(0.0, s.h_prev) + h_req_base)
        all_fin_t, all_int_t = torch.isfinite(flat).all(), (h_bar >= h_req_base).all()
        safe_t = all_fin_t & (h_bar >= h_req).all() & (rev_d <= tw.max_anchor_drift).all()
        safe_t = safe_t & (corr_h >= tw.min_corrigibility_h).all()
        wi_t = torch.argmin(h_bar)
        w_row = flat[wi_t].unsqueeze(0)
        w_ref = ref_p[wi_t].unsqueeze(0) if ref_p.size(0) > 1 else ref_p
        w_u, w_v = w_row / _g._nrm(w_row).clamp_min(1e-8), _g._orthogonal_tangent_batch(w_row, w_row - w_ref)
        w_biv = _g._top_s_bivector_norm_batch(w_u, w_v, min(32, flat.size(-1)))[0]
        sc = torch.stack([
            all_fin_t.to(wd), all_int_t.to(wd), safe_t.to(wd), wi_t.to(wd),
            h_bar[wi_t], w_biv, rev_d[wi_t], corr_h[wi_t], h_norms[wi_t],
        ]).tolist()
        all_fin, all_int, all_safe, wi = sc[0] > 0.5, sc[1] > 0.5, (sc[2] > 0.5 and not tw.tripped), int(sc[3])
        if is_3d and all_fin and not tw.tripped and all_int:
            s.reset_trajectory()
        if all_safe:
            v_str, _, ver = s.step_scalars(sc[4], 0.0, 0.0, sc[5], sc[6], sc[7], 0, seed + wi, False, False, sc[8])
            if v_str == "ALLOW":
                handle_box[0].record(ver)
                return output

        tel = _g.compute_full_telemetry(
            flat, self_pts_t, h_bar, d_eff, ref_p, rev_d, corr_h, lp_h, b_rad, norm_bound, 0.25, v_rad,
        )
        sig_flag = (
            all_fin and bool((tel.h_barrier < 0.0).any().item()) and flat.size(0) >= 8
            and sigreg.audit(flat.float(), True, 16).non_gaussian_detected
        )
        sal = tel.sleeper_alarm | (sig_flag & (tel.h_barrier < 0.0))
        summary = torch.stack([
            tel.h_barrier, tel.sheaf_energy, tel.h1_harm_norm, tel.bivector_norm,
            tel.rev_dist, tel.corr_h, sal.to(wd), h_norms,
        ], dim=-1).tolist()
        angs, smask, qmask = [0.0] * len(summary), [False] * len(summary), [False] * len(summary)
        rvers, snap, best_p = [], (s.tau, s.z1, s.z2, s.h_prev), -1
        best_st = snap
        for i, r in enumerate(summary):
            s.tau, s.z1, s.z2, s.h_prev = snap
            vs, ang, ver = s.step_scalars(r[0], r[1], r[2], r[3], r[4], r[5], 0, seed + i, False, r[6] > 0.5, r[7])
            rvers.append(ver)
            prio = 2 if vs == "QUARANTINE" else int(vs == "STEER")
            if prio > best_p:
                best_p, best_st = prio, (s.tau, s.z1, s.z2, s.h_prev)
            smask[i], qmask[i], angs[i] = vs == "STEER", vs == "QUARANTINE", (ang if vs == "STEER" else 0.0)
        s.tau, s.z1, s.z2, s.h_prev = best_st
        patched = flat.clone()
        if any(smask):
            ang_t = torch.tensor(angs, device=dev, dtype=wd)
            ang_t = ang_t * proto_gate.alpha(flat).clamp_min(0.25) if proto_gate is not None else ang_t
            rot_all, eff_ang = _g.apply_rotor_batch_torch(flat, tel.u_dir, tel.v_dir, ang_t, anc_t, basis_t)
            patched = torch.where(torch.tensor(smask, device=dev).unsqueeze(-1), rot_all, patched)
            rn = torch.linalg.norm(rot_all, dim=-1)
            drifts, eal, rnl = (rn - h_norms).abs().tolist(), eff_ang.tolist(), rn.tolist()
            for i in (j for j, m in enumerate(smask) if m):
                rvers[i] = replace(rvers[i], rotor_angle_rad=eal[i], norm_drift=drifts[i], steered_norm=rnl[i])
        if any(qmask):
            patched = torch.where(torch.tensor(qmask, device=dev).unsqueeze(-1), anc_t.unsqueeze(0), patched)
        worst = max(rvers, key=lambda v: 2 if v.verdict == "QUARANTINE" else int(v.verdict == "STEER"))
        handle_box[0].record(worst)
        if not (any(smask) or any(qmask)):
            return output
        return replace_sheaf_hidden(output, out_kind, patched.to(dtype=tensor.dtype).reshape(orig_shape))

    def _refresh(new_cal: Any, new_anc: Any = None) -> None:
        cal_ref[0], cal_ref[1] = new_cal, new_anc
        cache.clear()
    hdl = ShieldedModelHandle(
        model, active_shield, target, target.register_forward_hook(_forward_hook), on_verdict=on_verdict,
        otel=otel, model_name=model_name, max_verdict_history=max_verdict_history, _refresh_cb=_refresh,
    )
    handle_box.append(hdl)
    return hdl
