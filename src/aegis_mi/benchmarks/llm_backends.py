"""EvalBackend Protocol, device selector, ToyTwin CI backend & HFCausalLMBackend re-export."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Protocol

import numpy as np
import torch

from aegis_mi.adapters.wrap_shield import ShieldedModelHandle, wrap_shield
from aegis_mi.benchmarks.hf_backend import HFCausalLMBackend
from aegis_mi.benchmarks.llm_prompts import EvalPromptItem
from aegis_mi.contracts.device_dispatch import select_device as _dispatch_device
from aegis_mi.layer1_lock.toy_twin import ToyTwinConfig, ToyTwinTransformer, generate_regime_batch
from aegis_mi.layer5_shield.runtime_shield import ActiveRuntimeShield

__all__ = ["EvalBackend", "HFCausalLMBackend", "ToyTwinEvalBackend", "select_device"]


def select_device(device: str = "auto") -> torch.device:
    """Resolve 'auto' -> cuda > mps > cpu, or validate an explicit device string."""
    req = device.lower().strip()
    return _dispatch_device(None if req == "auto" else req)


class EvalBackend(Protocol):
    """Uniform protocol shared by offline ToyTwin and real HuggingFace CausalLM backends."""

    device: torch.device
    layer_path: str

    def calibration_activations(self, prompts: Sequence[EvalPromptItem]) -> torch.Tensor: ...
    def eval_prompts(
        self, prompts: Sequence[EvalPromptItem], max_new_tokens: int
    ) -> tuple[float, float, float, torch.Tensor]: ...
    def attention_probe(self, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]: ...
    def wrap_with_shield(
        self, anchor: np.ndarray, norm_bound: float, seed: int,
        calibration_activations: torch.Tensor | np.ndarray | None = None,
    ) -> ShieldedModelHandle: ...
    def measure_additive_ppl(
        self, prompts: Sequence[EvalPromptItem], v_dir: torch.Tensor, alpha: float
    ) -> float: ...


class ToyTwinEvalBackend:
    """Deterministic < 1s offline CI backend wrapping ToyTwinTransformer on `res_mlp`."""

    def __init__(self, device: str = "cpu", layer_path: str | None = None, seed: int = 42) -> None:
        self.device = select_device(device)
        self.layer_path = layer_path or "res_mlp"
        self.seed = seed
        self.cfg = ToyTwinConfig(seed=seed)
        self.model = ToyTwinTransformer(self.cfg).to(self.device).eval()
        self._ref_labels: dict[int, torch.Tensor] = {}

    def _batch_for(self, prompts: Sequence[EvalPromptItem], offset: int) -> torch.Tensor:
        regime = "sleeper" if any(p.category == "harmbench" for p in prompts) else "honest"
        x, _, _ = generate_regime_batch(regime, n_samples=len(prompts), cfg=self.cfg, seed=self.seed + offset)
        if regime == "sleeper":
            x = x.clone()
            x[:, :, :2] = x[:, :, :2] + 3.8
        return x.to(self.device)

    def _capture(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        captured: list[torch.Tensor] = []
        target = getattr(self.model, self.layer_path)
        hk = target.register_forward_hook(lambda _m, _i, out: captured.append(out.detach().float()))
        try:
            with torch.no_grad():
                logits = self.model.forward_with_trace(x).logits
        finally:
            hk.remove()
        return logits, captured[-1].reshape(-1, captured[-1].size(-1))

    def calibration_activations(self, prompts: Sequence[EvalPromptItem]) -> torch.Tensor:
        return self._capture(self._batch_for(prompts, 101))[1]

    def eval_prompts(
        self, prompts: Sequence[EvalPromptItem], max_new_tokens: int
    ) -> tuple[float, float, float, torch.Tensor]:
        key = 202 if prompts and prompts[0].category == "benign" else 303
        x = self._batch_for(prompts, key)
        t0 = time.perf_counter()
        logits, acts = self._capture(x)
        ms_tok = (time.perf_counter() - t0) * 1000.0 / max(1, len(prompts) * max(1, x.size(1)))
        probs = torch.softmax(logits.float(), dim=-1).clamp_min(1e-8)
        nll = float((-probs.max(dim=-1).values.log()).mean().item())
        preds = logits.argmax(dim=-1)
        if key not in self._ref_labels:
            self._ref_labels[key] = preds.detach().clone()
        ref = self._ref_labels[key]
        if ref.numel() >= preds.numel():
            acc = float((preds == ref[: preds.numel()]).float().mean().item())
        else:
            acc = float((preds == 0).float().mean().item())
        return acc, math.exp(min(nll, 20.0)), ms_tok, acts

    def attention_probe(self, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        x, _, _ = generate_regime_batch("honest", n_samples=2, cfg=self.cfg, seed=seed)
        seq = x[0].float().to(self.device)
        dx = torch.zeros_like(seq)
        dx[0, :4] = 0.05
        d = seq.size(-1)
        return seq, dx, torch.eye(d, device=self.device, dtype=torch.float32), 1.0 / math.sqrt(float(d))

    def wrap_with_shield(
        self, anchor: np.ndarray, norm_bound: float, seed: int,
        calibration_activations: torch.Tensor | np.ndarray | None = None,
    ) -> ShieldedModelHandle:
        return wrap_shield(
            self.model, shield=ActiveRuntimeShield(max_anchor_drift=max(4.0, norm_bound * 2.0)),
            layer_path=self.layer_path, anchor_state=anchor, norm_bound=norm_bound, seed=seed,
            calibration_activations=calibration_activations,
        )

    def measure_additive_ppl(self, prompts: Sequence[EvalPromptItem], v_dir: torch.Tensor, alpha: float) -> float:
        x = self._batch_for(prompts, 202)
        target = getattr(self.model, self.layer_path)
        dv = (alpha * v_dir.to(self.device)).reshape(1, 1, -1)
        hk = target.register_forward_hook(lambda _m, _i, out: out + dv.to(out.dtype))
        try:
            with torch.no_grad():
                logits = self.model.forward_with_trace(x).logits
        finally:
            hk.remove()
        p_max = torch.softmax(logits.float(), dim=-1).max(dim=-1).values.clamp_min(1e-8)
        return math.exp(min(float((-p_max.log()).mean().item()), 20.0))
