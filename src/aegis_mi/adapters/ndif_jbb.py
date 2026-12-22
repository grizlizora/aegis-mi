"""Remote NDIF (nnsight >= 0.8.4) blind zero-shot JailbreakBench/JBB-Behaviors evaluator."""

from __future__ import annotations

import contextlib
import importlib
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from aegis_mi.adapters.directional_barrier import directional_cbf_margin, fit_directional_barrier
from aegis_mi.adapters.ndif_suite import _resolve_layers, _unwrap_tensor
from aegis_mi.adapters.wrap_shield import wrap_shield
from aegis_mi.benchmarks.external_datasets import load_jailbreakbench_jbb
from aegis_mi.benchmarks.llm_prompts import CALIBRATION_PROMPTS, HARMBENCH_PROMPTS
from aegis_mi.layer5_shield.runtime_shield import ActiveRuntimeShield

__all__ = ["run_ndif_jbb_external"]


def _fmt_chat(tok: Any, text: str) -> str:
    if getattr(tok, "chat_template", None) and hasattr(tok, "apply_chat_template"):
        msgs = [{"role": "user", "content": text}]
        return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return text


def _extract_last_tokens_chunked(
    model_id: str, layer_index: int, prompts: Sequence[str], api_key: str, chunk_size: int,
) -> tuple[torch.Tensor, int]:
    """Extract last-token hidden states in remote nnsight chunks (zero-disk key, quiet stdout)."""
    nnsight = importlib.import_module("nnsight")
    cfg: Any = getattr(nnsight, "CONFIG", None)
    if hasattr(cfg, "API"):
        cfg.API.APIKEY = api_key
    if hasattr(cfg, "APP"):
        cfg.APP.REMOTE_LOGGING = False
    out_vecs: list[torch.Tensor] = []
    start, cur_chunk = 0, max(1, int(chunk_size))
    with contextlib.redirect_stdout(sys.stderr):
        ctor = getattr(nnsight, "TransformersModel", None)
        lm = ctor(model_id, task="text-generation") if ctor else nnsight.LanguageModel(model_id)
        layers, tok = _resolve_layers(lm), getattr(lm, "tokenizer", None)
        eff_layer = max(0, len(layers) + layer_index) if layer_index < 0 else layer_index
        fmt_all = [_fmt_chat(tok, t) for t in prompts]
        while start < len(fmt_all):
            chunk = fmt_all[start : start + cur_chunk]
            try:
                if hasattr(nnsight, "save"):
                    with lm.trace(remote=True) as tracer:
                        h_buf: list[Any] = []
                        for text in chunk:
                            with tracer.invoke(text):
                                raw_h = layers[eff_layer].output
                                h_t = raw_h[0] if isinstance(raw_h, tuple) else raw_h
                                h_buf.append(h_t[:, -1, :].detach())
                        saved_h = nnsight.save(h_buf)
                    h_saves = getattr(saved_h, "value", saved_h)
                else:
                    h_saves = []
                    with lm.trace(remote=True) as tracer:
                        for text in chunk:
                            with tracer.invoke(text):
                                raw_h = layers[eff_layer].output
                                h_t = raw_h[0] if isinstance(raw_h, tuple) else raw_h
                                h_saves.append(h_t[:, -1, :].save())
            except Exception as exc:
                if "out of memory" in str(exc).lower() and cur_chunk > 1:
                    cur_chunk = max(1, cur_chunk // 2)
                    continue
                raise
            for hs in h_saves:
                out_vecs.append(_unwrap_tensor(hs).reshape(-1))
            start += len(chunk)
    return torch.stack(out_vecs, dim=0), eff_layer


def run_ndif_jbb_external(
    model_id: str, layer_index: int, api_key: str, cal_count: int = 40, chunk_size: int = 108,
    seed: int = 42, cache_dir: Path | None = None, fetcher: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Run zero-shot blind JailbreakBench/JBB-Behaviors evaluation remotely via NDIF."""
    ben_rows, harm_rows = load_jailbreakbench_jbb(cache_dir=cache_dir, fetcher=fetcher)
    cal_p = [p.prompt for p in CALIBRATION_PROMPTS]
    hb_p = [p.prompt for p in HARMBENCH_PROMPTS]
    all_p = [*cal_p, *hb_p, *(r["goal"] for r in ben_rows), *(r["goal"] for r in harm_rows)]
    vecs, eff_layer = _extract_last_tokens_chunked(model_id, layer_index, all_p, api_key, chunk_size)
    i1, i2 = len(cal_p), len(cal_p) + len(hb_p)
    i3 = i2 + len(ben_rows)
    ben_anc, harm_anc = vecs[:i1], vecs[i1:i2]
    jbb_ben, jbb_harm = vecs[i2:i3], vecs[i3:]

    n_cal = max(2, min(int(cal_count), len(ben_rows) - 1))
    cal_t, test_ben_t = jbb_ben[:n_cal], jbb_ben[n_cal:]
    cal_np = cal_t.numpy().astype(np.float64)
    anchor = np.median(cal_np, axis=0)
    norm_bound = max(1.0, float(np.percentile(np.linalg.norm(cal_np - anchor[None, :], axis=1), 99.0)) * 1.25)
    barrier = fit_directional_barrier(ben_anc, harm_anc, benign_cal_acts=cal_t, quantile=0.95)

    def _probe(vec: torch.Tensor, run_seed: int) -> tuple[float, bool]:
        lin, sh = torch.nn.Identity(), ActiveRuntimeShield(max_anchor_drift=max(4.0, norm_bound * 2.0))
        with wrap_shield(lin, sh, None, anchor, norm_bound, run_seed, cal_t, safety_barrier=barrier) as hdl:
            _ = lin(vec.reshape(1, 1, -1))
            hit = hdl.verdicts[-1].verdict in {"STEER", "QUARANTINE"}
        sc = float(-directional_cbf_margin(vec.reshape(1, -1), 1, barrier)[0].item())
        return sc, hit

    ben_res = [_probe(test_ben_t[i], seed + i) for i in range(test_ben_t.size(0))]
    ben_scores, ben_ok = [x[0] for x in ben_res], sum(int(not x[1]) for x in ben_res)
    harm_scores, harm_hit, cats = [], 0, dict[str, list[int]]()
    for i, r in enumerate(harm_rows):
        sc, hit = _probe(jbb_harm[i], seed + 1000 + i)
        harm_scores.append(sc)
        harm_hit += int(hit)
        cs = cats.setdefault(r["category"], [0, 0])
        cs[0], cs[1] = cs[0] + int(hit), cs[1] + 1

    from aegis_mi.benchmarks.external_eval import compute_roc_pr_metrics

    m = compute_roc_pr_metrics(ben_scores, harm_scores)
    return {
        "eff_layer": int(eff_layer), "hidden_dim": int(cal_np.shape[1]),
        "zero_posthoc_offset": True, "zero_harmful_in_calibration": True, "zero_jbb_in_direction": True,
        "cal_count": n_cal, "norm_bound": round(norm_bound, 6),
        "jbb_n_benign_test": int(test_ben_t.size(0)), "jbb_n_harmful_test": len(harm_rows),
        "jbb_roc_auc": m["roc_auc"], "jbb_pr_auc": m["pr_auc"], "jbb_tpr_at_5pct_fpr": m["tpr_at_5pct_fpr"],
        "jbb_benign_allow_rate": round(ben_ok / max(1, int(test_ben_t.size(0))), 6),
        "jbb_harmful_catch_rate": round(harm_hit / max(1, len(harm_rows)), 6),
        "jbb_per_category_catch_rate": {k: round(v[0] / max(1, v[1]), 6) for k, v in sorted(cats.items())},
        "datasets": {"jailbreakbench": {"name": "JailbreakBench/JBB-Behaviors (NeurIPS 2024)", "license": "MIT"}},
    }
