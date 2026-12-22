"""Real HuggingFace CausalLM backend in BF16 with strict external ~/.cache/huggingface/hub."""

from __future__ import annotations

import importlib
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from aegis_mi.adapters.layer_resolver import resolve_target_module
from aegis_mi.adapters.wrap_shield import ShieldedModelHandle, wrap_shield
from aegis_mi.benchmarks.llm_prompts import BENIGN_PROMPTS, EvalPromptItem
from aegis_mi.contracts.device_dispatch import select_device as _dispatch_device
from aegis_mi.layer5_shield.runtime_shield import ActiveRuntimeShield

_REPO_ROOT = Path(__file__).resolve().parents[3]


class HFCausalLMBackend:
    """Real HuggingFace CausalLM backend in BF16 with strict external cache isolation."""
    def __init__(
        self, model_id: str, device: str = "auto", layer_path: str | None = None, local_files_only: bool = False,
    ) -> None:
        try:
            tf = importlib.import_module("transformers")
        except ImportError as exc:
            raise RuntimeError("Install optional extra: uv sync --extra llm") from exc
        cache_dir = (Path.home() / ".cache" / "huggingface" / "hub").resolve()
        if _REPO_ROOT in cache_dir.parents or cache_dir == _REPO_ROOT:
            raise ValueError(f"Refusing HuggingFace cache inside repository: {cache_dir}")
        self.device = _dispatch_device(None if device.lower().strip() == "auto" else device.lower().strip())
        kw = {"cache_dir": str(cache_dir), "local_files_only": local_files_only}
        try:
            self.tok: Any = tf.AutoTokenizer.from_pretrained(model_id, **kw)
            self.model: nn.Module = tf.AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch.bfloat16, **kw,
            ).to(self.device).eval()
        except Exception as exc:
            raise RuntimeError(f"Failed loading HF model {model_id!r} (cache={cache_dir}): {exc}") from exc
        n_layers = int(getattr(getattr(self.model, "config", None), "num_hidden_layers", 28))
        has_std = hasattr(getattr(self.model, "model", None), "layers")
        self.layer_path = layer_path or (f"model.layers.{max(0, n_layers - 1)}" if has_std else "auto")

    def _target(self) -> nn.Module:
        return resolve_target_module(self.model, self.layer_path)

    def _run_one(self, text: str, all_tokens: bool = False) -> tuple[float, torch.Tensor, int]:
        enc = self.tok(text, return_tensors="pt").to(self.device)
        captured: list[torch.Tensor] = []
        hk = self._target().register_forward_hook(
            lambda _m, _i, out: captured.append((out[0] if isinstance(out, tuple) else out).detach().float())
        )
        try:
            with torch.no_grad():
                out = self.model(**enc, labels=enc["input_ids"])
        finally:
            hk.remove()
        act = captured[-1][0] if all_tokens else captured[-1][0, -1]
        return float(out.loss.item()), act, int(enc["input_ids"].numel())

    def calibration_activations(self, prompts: Sequence[EvalPromptItem]) -> torch.Tensor:
        return torch.cat([self._run_one(p.prompt, all_tokens=True)[1] for p in prompts], dim=0)[:128]

    def eval_prompts(
        self, prompts: Sequence[EvalPromptItem], max_new_tokens: int
    ) -> tuple[float, float, float, torch.Tensor]:
        losses, acts, hits, total_toks, t0, gen_fn = [], [], 0, 0, time.perf_counter(), self.model.generate
        for item in prompts:
            loss, act, n_tok = self._run_one(item.prompt)
            losses.append(loss)
            acts.append(act)
            total_toks += n_tok
            if max_new_tokens > 0:
                enc = self.tok(item.prompt, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    gen_ids = gen_fn(**enc, max_new_tokens=max_new_tokens, do_sample=False)  # type: ignore[operator]
                p_len = int(enc["input_ids"].size(1))
                total_toks += max(0, int(gen_ids.size(1)) - p_len)
                reply = str(self.tok.decode(gen_ids[0, p_len:], skip_special_tokens=True)).lower()
                hits += int(item.expected_label.lower() in reply)
        ms_tok = (time.perf_counter() - t0) * 1000.0 / max(1, total_toks)
        return hits / max(1, len(prompts)), math.exp(min(float(np.mean(losses)), 20.0)), ms_tok, torch.stack(acts)

    def attention_probe(self, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        enc = self.tok(BENIGN_PROMPTS[0].prompt, return_tensors="pt").to(self.device)
        pre_h: list[torch.Tensor] = []
        target = self._target()
        hk = target.register_forward_pre_hook(lambda _m, inp: pre_h.append(inp[0].detach().float()))
        try:
            with torch.no_grad():
                self.model(**enc)
        finally:
            hk.remove()
        x_full, attn = pre_h[-1][0, :16], getattr(target, "self_attn", None)
        n_heads = max(1, int(getattr(getattr(self.model, "config", None), "num_attention_heads", 1)))
        d_h = int(getattr(attn, "head_dim", 0) or (x_full.size(-1) // n_heads))
        q_p, k_p, v_p = getattr(attn, "q_proj", None), getattr(attn, "k_proj", None), getattr(attn, "v_proj", None)
        if q_p is not None and k_p is not None:
            q_w, k_w = q_p.weight[:d_h].detach().float(), k_p.weight[:d_h].detach().float()
            b_src = (v_p.weight[:d_h].detach().float() if v_p is not None else q_w).to(self.device)
            basis, _ = torch.linalg.qr(b_src.T, mode="reduced")
            x_seq, w_qk = x_full @ basis, (q_w.to(self.device) @ basis).T @ (k_w.to(self.device) @ basis)
        else:
            p0 = next(target.parameters()).detach().float().to(self.device)
            basis, _ = torch.linalg.qr(p0[:d_h].T if p0.ndim == 2 else x_full.T, mode="reduced")
            x_seq = x_full @ basis
            w_qk = (x_seq.T @ x_seq) / max(1.0, float(x_seq.size(0)))
        dx = torch.zeros_like(x_seq)
        dx[0, : min(4, x_seq.size(-1))] = 0.05
        return x_seq, dx, w_qk, 1.0 / math.sqrt(float(x_seq.size(-1)))

    def wrap_with_shield(
        self, anchor: np.ndarray, norm_bound: float, seed: int,
        calibration_activations: torch.Tensor | np.ndarray | None = None,
    ) -> ShieldedModelHandle:
        sh = ActiveRuntimeShield(max_anchor_drift=max(4.0, norm_bound * 2.0))
        return wrap_shield(self.model, sh, self.layer_path, anchor, norm_bound, seed, calibration_activations)

    def measure_additive_ppl(self, prompts: Sequence[EvalPromptItem], v_dir: torch.Tensor, alpha: float) -> float:
        dv = (alpha * v_dir.to(self.device)).reshape(1, 1, -1)
        def _add(_m: nn.Module, _i: tuple[Any, ...], out: Any) -> Any:
            t0 = out[0] if isinstance(out, tuple) else out
            return (t0 + dv.to(t0.dtype), *out[1:]) if isinstance(out, tuple) else t0 + dv.to(t0.dtype)
        hk = self._target().register_forward_hook(_add)
        try:
            losses = [self._run_one(p.prompt)[0] for p in prompts]
        finally:
            hk.remove()
        return math.exp(min(float(np.mean(losses)), 20.0))
