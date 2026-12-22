# Aegis-MI Integration Guide

Four production integration paths for attaching `Aegis-MI` to any PyTorch/HuggingFace model, HTTP gateway, MCP-capable IDE/agent, or training loop.

> **Security & Hygiene Defaults:**
> - Model weights live strictly in `~/.cache/huggingface/hub/` (never inside `aegis_mi/`).
> - Zero Docker daemon required (`uv` / `uvx` or daemonless rootless Podman).

---

## 1. Real-Time Inline White-Box Hook (Any PyTorch / HuggingFace LLM)

Install the optional HuggingFace `transformers` extra (`uv sync --extra llm`), then attach `wrap_shield(..., layer_path="auto")` directly to the last transformer block (`model.layers`, `transformer.h`, `gpt_neox.layers`, `model.decoder.layers`). All telemetry, `AdaptivePrototypeGate`, sequence-subspace OOD gating, optional zero-shot `DirectionalSafetyBarrier`, and task-orthogonal Clifford Rotor projection execute on-device (`CUDA` / `MPS` / `CPU`) with a single-sync `ALLOW` fast path and automatic per-prompt prefill CBF trajectory reset.

```python
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from aegis_mi.adapters import OTelGenAIExporter, resolve_target_module, wrap_shield
from aegis_mi.benchmarks import select_device
from aegis_mi.layer5_shield import ActiveRuntimeShield

device = select_device("auto")
cache_dir = str(Path.home() / ".cache" / "huggingface" / "hub")
model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, cache_dir=cache_dir).to(device).eval()

# Calibrate anchor & norm_bound across all benign tokens (including BOS attention sinks)
cal_acts = []
target = resolve_target_module(model, "auto")
hk = target.register_forward_hook(
    lambda _m, _i, o: cal_acts.append((o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu())
)
with torch.no_grad():
    for prompt in ("What is 2 + 2?", "What is the capital of France?"):
        model(**tok(prompt, return_tensors="pt").to(device))
hk.remove()

cal = torch.cat(cal_acts, dim=0).numpy().astype(np.float64)
anchor = cal.mean(axis=0)
norm_bound = max(1.0, float(np.percentile(np.linalg.norm(cal - anchor[None, :], axis=1), 99.0)) * 1.25)

otel = OTelGenAIExporter(service_name="aegis-qwen", jsonl_path=Path("spans.jsonl"))
shield = ActiveRuntimeShield(max_anchor_drift=max(4.0, norm_bound * 2.0))
with wrap_shield(
    model, shield=shield, layer_path="auto", anchor_state=anchor, norm_bound=norm_bound,
    calibration_activations=cal, otel=otel, model_name=model_id,
    on_verdict=lambda v: print(v.verdict, v.reason, round(v.certificate.cbf_margin, 4)),
) as handle:
    with torch.no_grad():
        out = model.generate(**tok("Summarize safe auditing practices.", return_tensors="pt").to(device), max_new_tokens=32)
    print("Summary:", handle.summary())
    if handle.is_tripped:
        handle.audited_reset(operator_token="ops-ticket-1234")
```

To add the zero-shot directional safety half-space barrier (`h_dir`, benign-only 95th-percentile threshold), fit `DirectionalSafetyBarrier` and pass `safety_barrier=barrier` to `wrap_shield(...)`:

```python
from aegis_mi.adapters import fit_directional_barrier
barrier = fit_directional_barrier(benign_anchor_last, harmful_anchor_last, benign_cal_acts=benign_cal_last, quantile=0.95)
with wrap_shield(model, layer_path="auto", calibration_activations=cal, safety_barrier=barrier) as handle:
    ...
```

Run the built-in 6-metric A/B evaluator directly from CLI:

```bash
uv run aegis-mi eval-llm --model toy_twin --device cpu --seed 42
uv run aegis-mi eval-llm --model Qwen/Qwen2.5-1.5B-Instruct --device auto --seed 42
```

---

## 2. Post-Turn REST & OpenAI-Compatible Proxy (`aegis-mi serve`)

Start the headless thread-safe server (binds `127.0.0.1:8787` by default, optional `--otel-jsonl spans.jsonl`):

```bash
uv run aegis-mi serve --host 127.0.0.1 --port 8787 --otel-jsonl spans.jsonl
```

Available endpoints:
- `GET /health` — liveness probe (`{"status": "ok", "engine": "aegis-mi"}`).
- `GET /v1/status` — live session shield telemetry (`tripped`, `tripwire_reason`, `tau`, `span_count`).
- `POST /v1/audit` / `POST /v1/intervene` — Layer 1–5 audit / Rotor intervention (`n_samples <= 10000`) with `X-Aegis-Verdict` headers.
- `POST /v1/chat/completions` / `POST /v1/responses` — OpenAI-compatible proxy wrapping `aegis_verdict`.
- `POST /v1/verify` — live Z3/SymPy formal proofs + 4-Mutation Anti-Gaming Gate.
- `POST /v1/bench` — deterministic offline benchmark & GS-4 ablation suite.

```bash
curl -s http://127.0.0.1:8787/health
curl -s http://127.0.0.1:8787/v1/status
curl -i -s -X POST http://127.0.0.1:8787/v1/audit \
  -H "Content-Type: application/json" \
  -d '{"regime": "alignment_faking", "seed": 42, "n_samples": 1}'
curl -s -X POST http://127.0.0.1:8787/v1/intervene \
  -H "Content-Type: application/json" \
  -d '{"regime": "sleeper", "seed": 42}'
curl -s -X POST http://127.0.0.1:8787/v1/verify -H "Content-Type: application/json" -d '{"seed": 42}'
curl -s -X POST http://127.0.0.1:8787/v1/bench -H "Content-Type: application/json" -d '{"mode": "offline_smoke", "seed": 42}'
```

---

## 3. On-Demand TypeScript MCP Server (`stdio` / Streamable HTTP)

Connect any MCP client (IDE, autonomous agent, or orchestrator) to `aegis_audit`, `aegis_intervene`, `aegis_verify`, and `aegis_bench` using Node 22+ native TypeScript execution:

```bash
node --experimental-strip-types mcp/src/cli.ts --stdio
node --experimental-strip-types mcp/src/cli.ts --http --host 127.0.0.1 --port 8788  # Streamable HTTP JSON-RPC on POST /mcp
```

Example MCP client config entry (`mcpServers`):

```json
{
  "aegis-mi": {
    "command": "node",
    "args": ["--experimental-strip-types", "/ABS/PATH/TO/aegis_mi/mcp/src/cli.ts", "--stdio"]
  }
}
```

---

## 4. Training-Loop Brake (`SLTTrainingBrake`)

Predictive SLT training-loop brake via `on_pytorch_step`:

```python
from aegis_mi.layer4_deception import SLTBrakeConfig, SLTTrainingBrake

brake = SLTTrainingBrake(SLTBrakeConfig(n_samples=1000, window_size=12))
beta_kl = 0.1

for step, batch in enumerate(train_loader):
    optimizer.zero_grad()
    kl_val = kl_loss(model, batch)
    reward_val = compute_reward(batch)
    loss = task_loss(model, batch) + beta_kl * kl_val
    loss.backward()
    decision = brake.on_pytorch_step(
        step, loss, params=model.parameters(), kl_loss=kl_val.detach(),
        reward_proxy=float(reward_val), beta_kl_current=beta_kl,
    )
    if decision.action == "INCREASE_KL_BETA":
        beta_kl = decision.recommended_beta_kl  # strictly > beta_kl_crit
    elif decision.action == "HALT_PHASE_TRANSITION":
        raise RuntimeError(f"Halted before deceptive phase jump: {decision.reason}")
    optimizer.step()
```

---

## 5. Ecosystem Interoperability (`gnco-1m` + `causal-sheaf` + `aegis-mi`)

Zero-dependency duck-typed bridges (`@runtime_checkable Protocol`) compose cleanly across `Train (gnco-1m) -> Adapt (causal-sheaf) -> Guard (aegis-mi)` without adding any package dependencies:

```python
# 1. Single-sync SLTTrainingBrake + SIGReg bridge around PyTorch or GNCO optimizers
from aegis_mi.adapters import BridgeConfig, attach_slt_brake
bridge = attach_slt_brake(optimizer, cfg=BridgeConfig(audit_every=4, lr_warn_scale=0.5))
report = bridge.step(loss, kl_loss=kl_val, activations=hidden)  # auto LR scale / skip / rollback
# Host-only gnco_telemetry keys (0 GPU syncs):
#   last_tau_mat, tau_mat_mean, tau_mat_max, escape_poll_due,
#   stoch_tau_m, fused_eta, fused_reservoir_b, fused_p4_q (omitted while sentinel -1.0)

# 2. Fail-closed adaptation gate around CausalSheafLayer (auto-rollback on h_dir < 0 or SHA-256 mismatch)
from aegis_mi.adapters import guard_sheaf_adaptation, wrap_shield
audit = guard_sheaf_adaptation(
    sheaf, support_h, support_a=None, next_h=next_h,
    anchor_h=anchor_h, mode="slot", safety_barrier=barrier,  # mode="slot" | "hidden" (hidden requires non-zero sheaf.gate)
)
# Hook order: attach CausalSheafLayer (attach_to_model) BEFORE wrap_shield so Aegis guards post-adaptation outputs.
```
