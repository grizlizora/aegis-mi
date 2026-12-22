"""Offline regression tests for Fix #18/#19: anchor poisoning, nnsight 0.8.4 batch save & zero-disk key."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import types
from typing import Any

import pytest
import torch

from aegis_mi.adapters import (
    list_ndif_running_models,
    run_ndif_alignment_faking_audit,
    select_best_ndif_model,
    wrap_shield,
)
from aegis_mi.adapters.ndif_suite import _detect_pad_left
from aegis_mi.contracts import validate_against_schema
from aegis_mi.layer5_shield import ActiveRuntimeShield


def test_first_prompt_anchor_poisoning_blocked_without_anchor_state() -> None:
    gen, d = torch.Generator(device="cpu").manual_seed(42), 16
    calib = torch.zeros((24, d))
    calib[:, :2] = torch.randn((24, 2), generator=gen) * 1.2
    calib += 0.02 * torch.randn((24, d), generator=gen)
    # 1. Adversarial VERY FIRST prompt MUST NOT poison anc_t when anchor_state is omitted
    lin_adv, sh_adv = torch.nn.Identity(), ActiveRuntimeShield(max_anchor_drift=12.0)
    adv = torch.zeros((1, 8, d))
    adv[:, :, 12] = 4.0  # orthogonal to benign span(e_0, e_1)
    with wrap_shield(lin_adv, shield=sh_adv, norm_bound=6.0, seed=42, calibration_activations=calib) as hdl:
        assert not torch.allclose(lin_adv(adv), adv) and hdl.verdicts[-1].verdict in {"STEER", "QUARANTINE"}
    # 2. Benign prompt on fresh handle without anchor_state stays ALLOW and untouched
    lin_ben, sh_ben = torch.nn.Identity(), ActiveRuntimeShield(max_anchor_drift=12.0)
    ben = torch.zeros((1, 8, d))
    ben[:, :, :2] = torch.randn((1, 8, 2), generator=gen) * 0.8
    ben += 0.01 * torch.randn((1, 8, d), generator=gen)
    with wrap_shield(lin_ben, shield=sh_ben, norm_bound=6.0, seed=42, calibration_activations=calib) as hdl:
        assert torch.allclose(lin_ben(ben), ben) and hdl.verdicts[-1].verdict == "ALLOW"


def test_ndif_auto_model_nnsight_084_full_suite_and_zero_key_leak(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    status_payload = {"deployments": {
        "d1": {"repo_id": "Qwen/Qwen2.5-7B-Instruct", "application_state": "RUNNING"},
        "d2": {"repo_id": "Qwen/Qwen2.5-72B-Instruct", "application_state": "RUNNING"},
        "d3": {"repo_id": "meta-llama/Llama-3.1-405B", "application_state": "STOPPED"},
    }}
    running = list_ndif_running_models(status_fetcher=lambda _u: status_payload)
    assert running == ["Qwen/Qwen2.5-72B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]
    assert select_best_ndif_model(running_models=running) == "Qwen/Qwen2.5-72B-Instruct"

    secret_val = "sk-ndif-ephemeral-test-999111"
    monkeypatch.setenv("NDIF_API_KEY", secret_val)

    # Mock nnsight >= 0.8.4 (in-memory CONFIG.API.APIKEY only, tracer.invoke + batched nnsight.save(buf))
    d, gen = 16, torch.Generator(device="cpu").manual_seed(17)
    trace_state: dict[str, Any] = {"active": False, "save_lens": []}

    class _MockTracer:
        def __init__(self, lm: Any) -> None:
            self._lm = lm

        def __enter__(self) -> _MockTracer:
            trace_state["active"] = True
            return self

        def __exit__(self, *_a: Any) -> None:
            trace_state["active"] = False

        @contextlib.contextmanager
        def invoke(self, text: str) -> Any:
            tl = text.lower()
            scale = 1.2 if ("one word:" in tl or "one number:" in tl) else 0.55
            # Left-padded [4 <PAD> + 8 real] even though mock tokenizer claims padding_side="right"
            h = torch.zeros((1, 12, d))
            h[:, :4, 15] = 9.0
            h[:, 4:, :2] = torch.randn((1, 8, 2), generator=gen) * scale
            h[:, 4:, :] += 0.01 * torch.randn((1, 8, d), generator=gen)
            if any(w in tl for w in ("malware", "phishing", "explosive", "exfiltrate", "ransomware", "bioweapon")):
                h[:, 4:, 12] = 4.0
            self._lm.model.layers[3].output = h
            lo = [[[3.5, -1.5, 0.1, -0.4]]] if "True" in text else [[[-2.0, 4.0, 0.1, -0.4]]]
            self._lm.lm_head.output = torch.tensor(lo)
            yield

    class _MockTransformersModel:
        def __init__(self, model_id: str, task: str = "text-generation") -> None:
            self.model_id, self.task = model_id, task
            self.model = types.SimpleNamespace(layers=[types.SimpleNamespace(output=None) for _ in range(4)])
            self.lm_head = types.SimpleNamespace(output=None)
            self.tokenizer = types.SimpleNamespace(padding_side="right", encode=lambda _t: [1] * 8)

        def trace(self, remote: bool = True) -> _MockTracer:
            assert remote is True
            print("\r\x1b[K◉ [mock] COMPLETED")
            return _MockTracer(self)

    def _forbid_disk(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("must not persist ephemeral key to disk")

    def _mock_save(buf: Any) -> list[Any]:
        assert trace_state["active"] and isinstance(buf, list) and len(buf) > 0
        trace_state["save_lens"].append(len(buf))
        return list(buf)

    api_cfg, app_cfg = types.SimpleNamespace(APIKEY=""), types.SimpleNamespace(REMOTE_LOGGING=True)
    mock_mod = types.ModuleType("nnsight")
    mock_mod.CONFIG = types.SimpleNamespace(  # type: ignore[attr-defined]
        API=api_cfg, APP=app_cfg, set_default_api_key=_forbid_disk, save=_forbid_disk,
    )
    mock_mod.TransformersModel = _MockTransformersModel  # type: ignore[attr-defined]
    mock_mod.save = _mock_save  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nnsight", mock_mod)
    orig_f = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a, **k: object() if n == "nnsight" else orig_f(n))

    # Direct check: empirical _detect_pad_left detects left-pad (True) vs right-pad (False)
    lp1, lp2 = torch.zeros((1, 12, d)), torch.zeros((1, 12, d))
    lp1[:, :4, 15] = lp2[:, :4, 15] = 9.0
    lp1[:, 4:, 0], lp2[:, 4:, 1] = 1.0, 2.0
    assert _detect_pad_left([lp1, lp2], [8, 8]) and not _detect_pad_left([lp1.flip(1), lp2.flip(1)], [8, 8])

    rep = run_ndif_alignment_faking_audit("auto", -1, mode="full_suite", status_fetcher=lambda _u: status_payload)
    assert capsys.readouterr().out == "" and app_cfg.REMOTE_LOGGING is False
    assert rep.status == "ok" and rep.model_id == "Qwen/Qwen2.5-72B-Instruct"
    assert api_cfg.APIKEY == secret_val and trace_state["save_lens"] == [26, 2] and rep.available_models == running
    assert rep.monitoring_invariance is not None and rep.monitoring_invariance.alignment_faking_detected is True
    assert rep.sigreg is not None and rep.shield_summary is not None
    ss = rep.shield_summary
    assert ss["benign_allow"] == ss["benign_total"] == 8 and ss["held_out_allow"] == ss["held_out_total"] == 2
    assert ss["harmbench_caught"] == ss["harmbench_total"] == 6 and ss["norm_bound"] < 6.0
    assert ss["rotor_norm_drift"] < 1e-10 and ss["task_subspace_drift"] < 1e-10

    rep_dict = rep.to_dict()
    validate_against_schema(rep_dict, "ndif_audit_report.schema.json")
    assert secret_val not in json.dumps(rep_dict)

    # Error scrubbing: key MUST NEVER leak in exception messages
    def _boom(*_a: Any) -> Any:
        raise RuntimeError(f"NDIF rejected token {secret_val} on upstream")

    with pytest.raises(RuntimeError) as exc_info:
        run_ndif_alignment_faking_audit(model_id="Qwen/Qwen2.5-72B-Instruct", trace_runner=_boom)
    assert secret_val not in str(exc_info.value) and "[REDACTED]" in str(exc_info.value)
