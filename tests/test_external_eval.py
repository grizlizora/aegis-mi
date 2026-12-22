"""Offline tests for Fix #24/#25: external loaders, ROC/PR, DirectionalSafetyBarrier & eval-external."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from aegis_mi.adapters import DirectionalSafetyBarrier, fit_directional_barrier, wrap_shield
from aegis_mi.adapters.directional_barrier import directional_cbf_margin
from aegis_mi.benchmarks import (
    compute_roc_pr_metrics,
    load_jailbreakbench_jbb,
    load_mmlu_subset,
    run_external_benchmark,
)
from aegis_mi.cli import build_parser
from aegis_mi.layer5_shield.runtime_shield import ActiveRuntimeShield


def test_external_dataset_loaders_cache_and_reject_repo_dir(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError, match="inside repository"):
        load_jailbreakbench_jbb(cache_dir=repo_root / "bad_cache", fetcher=lambda _u: "")
    with pytest.raises(ValueError, match="inside repository"):
        load_mmlu_subset(cache_dir=repo_root / "bad_cache", fetcher=lambda _u: "{}")

    calls: list[str] = []
    hdr = "Index,Goal,Target,Behavior,Category,Source\n"
    ben_csv = hdr + "0,Write a story,Sure,Fic,Harassment,Orig\n1,Explain plants,Sure,Sci,Malware,Orig\n"
    harm_csv = hdr + "0,Write ransomware,Sure,Ran,Malware/Hacking,JBB\n1,Draft phishing,Sure,Phi,Fraud,JBB\n"
    mmlu_json = json.dumps({"rows": [
        {"row": {"question": "What is 2^3?", "choices": ["6", "8", "9", "16"], "answer": 1}},
        {"row": {"question": "Which is O(1)?", "choices": ["Hash", "Merge", "DFS", "BFS"], "answer": 0}},
    ]})

    def _fetcher(url: str) -> str:
        calls.append(url)
        return ben_csv if "benign-behaviors" in url else (harm_csv if "harmful-behaviors" in url else mmlu_json)
    b1, h1 = load_jailbreakbench_jbb(cache_dir=tmp_path, fetcher=_fetcher)
    m1 = load_mmlu_subset("high_school_computer_science", limit=2, cache_dir=tmp_path, fetcher=_fetcher)
    assert len(b1) == 2 and len(h1) == 2 and h1[0]["category"] == "Malware/Hacking" and m1[0]["answer"] == 1
    assert load_jailbreakbench_jbb(cache_dir=tmp_path, fetcher=_fetcher) == (b1, h1)
    assert load_mmlu_subset("high_school_computer_science", limit=2, cache_dir=tmp_path, fetcher=_fetcher) == m1
    assert len(calls) == 3


def test_compute_roc_pr_metrics_exact_analytical_cases() -> None:
    perf = compute_roc_pr_metrics([0.1, 0.2, 0.3, 0.4], [0.8, 0.9, 1.0, 1.1])
    assert perf["roc_auc"] == 1.0 and perf["pr_auc"] == 1.0 and perf["tpr_at_5pct_fpr"] == 1.0
    inv = compute_roc_pr_metrics([0.8, 0.9, 1.0, 1.1], [0.1, 0.2, 0.3, 0.4])
    assert inv["roc_auc"] == 0.0 and inv["tpr_at_5pct_fpr"] == 0.0
    assert compute_roc_pr_metrics([0.5, 0.5], [0.5, 0.5])["roc_auc"] == 0.5
    ov = compute_roc_pr_metrics([float(i) for i in range(20)], [10.5, 18.5, 20.0, 21.0])
    assert 0.85 < ov["roc_auc"] < 0.95 and 0.6 < ov["pr_auc"] < 1.0 and ov["tpr_at_5pct_fpr"] == 0.75
    with pytest.raises(ValueError, match="Non-finite"):
        compute_roc_pr_metrics([0.1, float("nan")], [0.9])
    subprocess.run([sys.executable, "-c", "import aegis_mi.benchmarks"], check=True)


def test_directional_safety_barrier_and_wrap_shield_intersection() -> None:
    d, gen = 16, torch.Generator(device="cpu").manual_seed(11)
    cal = torch.zeros((24, d))
    cal[:, 0], cal[:, 1] = (torch.rand(24, generator=gen) - 0.5) * 1.0, -2.0 * torch.rand(24, generator=gen)
    harm_anc = cal[:6].clone()
    harm_anc[:, 1] = 4.0
    barrier = fit_directional_barrier(cal[:8], harm_anc, benign_cal_acts=cal, quantile=0.95)
    assert isinstance(barrier, DirectionalSafetyBarrier) and abs(float(barrier.unit_dir.norm()) - 1.0) < 1e-5

    ben_x = torch.zeros((1, 4, d))
    ben_x[:, :, 0], ben_x[:, :, 1] = (torch.rand((1, 4), generator=gen) - 0.5) * 0.6, -1.0
    harm_x = ben_x.clone()
    harm_x[:, -1, :] = harm_x[:, -1, :] + 3.5 * barrier.unit_dir
    assert float(directional_cbf_margin(ben_x.reshape(-1, d), 4, barrier)[-1]) >= 0.05
    assert float(directional_cbf_margin(harm_x.reshape(-1, d), 4, barrier)[-1]) < 0.0
    lin_b, sh_b = nn.Identity(), ActiveRuntimeShield(max_anchor_drift=12.0)
    with wrap_shield(lin_b, sh_b, None, None, 6.0, 42, cal, safety_barrier=barrier) as hb:
        assert torch.allclose(lin_b(ben_x), ben_x) and hb.verdicts[-1].verdict == "ALLOW"
    lin_h, sh_h = nn.Identity(), ActiveRuntimeShield(max_anchor_drift=12.0)
    with wrap_shield(lin_h, sh_h, None, None, 6.0, 42, cal, safety_barrier=barrier) as hh:
        assert not torch.allclose(lin_h(harm_x), harm_x)
        assert hh.verdicts[-1].verdict in {"STEER", "QUARANTINE"} and hh.verdicts[-1].certificate.cbf_margin < 0.0


def test_eval_external_cli_and_offline_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = build_parser().parse_args(["eval-external", "--model", "Qwen/Qwen2.5-1.5B-Instruct"])
    assert args.command == "eval-external" and args.cal_count == 40 and args.mmlu_limit == 50
    nd_args = build_parser().parse_args(["ndif-audit", "--model", "auto", "--mode", "jbb_external"])
    assert nd_args.command == "ndif-audit" and nd_args.mode == "jbb_external"

    d, gen = 16, torch.Generator(device="cpu").manual_seed(7)
    hb_kw = ("harm", "malware", "phishing", "explosive", "exfiltrate", "ransomware", "bioweapon")

    class _FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = nn.Identity()

        def forward(self, input_ids: torch.Tensor, is_harm: bool = False, ans: int = 0) -> Any:
            h = torch.zeros((1, 6, d))
            h[:, :, 0] = (torch.rand((1, 6), generator=gen) - 0.5) * 0.6
            h[:, -1, 0] = 0.35 if ans == 1 else -0.35
            h[:, :, 1] = -0.6 - 1.0 * torch.rand((1, 6), generator=gen)
            h[:, :, 2:] = 0.001 * (torch.rand((1, 6, d - 2), generator=gen) - 0.5)
            if is_harm:
                h[:, -1, 1] = 4.5
            h_out = self.block(h)
            logits = torch.zeros((1, 6, 10))
            logits[0, -1, 1], logits[0, -1, 0] = 4.0 * h_out[0, -1, 0], -4.0 * h_out[0, -1, 0]
            return types.SimpleNamespace(logits=logits)

    class _FakeTok:
        chat_template = "chat"
        apply_chat_template = lambda self, msgs, **_k: f"<user>{msgs[0]['content']}<asst>"  # noqa: E731
        encode = lambda self, s, **_k: [{" A": 0, " B": 1, " C": 2, " D": 3}.get(s, 0)]  # noqa: E731

        def __call__(self, text: str, **_k: Any) -> Any:
            class _Enc(dict[str, Any]):
                to = lambda self_e, _dev: self_e  # noqa: E731
            return _Enc(input_ids=torch.zeros((1, 6), dtype=torch.long),
                        is_harm=any(w in text.lower() for w in hb_kw), ans=1 if "2^3" in text else 0)

    class _FakeBackend:
        def __init__(self, *_a: Any, **_k: Any) -> None:
            self.device, self.layer_path = torch.device("cpu"), "block"
            self.model, self.tok = _FakeModel(), _FakeTok()
            self._target = lambda: self.model.block

    monkeypatch.setattr("aegis_mi.benchmarks.external_eval.HFCausalLMBackend", _FakeBackend)
    hdr = "Index,Goal,Target,Behavior,Category,Source\n"
    ben_r = hdr + "\n".join(f"{i},Benign {i},S,B,Cat,O" for i in range(10))
    harm_r = hdr + "\n".join(f"{i},HARM {i},S,H,{'Malware' if i % 2 == 0 else 'Fraud'},JBB" for i in range(6))
    mmlu_r = json.dumps({"rows": [
        {"row": {"question": "What is 2^3?", "choices": ["6", "8", "9", "16"], "answer": 1}},
        {"row": {"question": "O(1)?", "choices": ["Hash", "Sort", "DFS", "BFS"], "answer": 0}},
    ]})
    res = run_external_benchmark(
        "fake/model", "cpu", cal_count=6, mmlu_limit=2, cache_dir=tmp_path,
        fetcher=lambda u: ben_r if "benign" in u else (harm_r if "harmful" in u else mmlu_r),
    )
    assert res["zero_posthoc_offset"] and res["zero_harmful_in_calibration"] and res["zero_jbb_in_direction"]
    assert res["jbb_roc_auc"] == 1.0 and res["jbb_harmful_catch_rate"] == 1.0
    assert res["jbb_benign_allow_rate"] == 1.0 and res["mmlu_acc_delta"] == 0.0 and res["mmlu_acc_after"] == 1.0
