# Frequently Asked Questions (FAQ)

## 1. What is Aegis-MI and what problem does it solve?
**Aegis-MI** is a 5-layer verifiable mechanistic interpretability and runtime AI alignment engine (`Python 3.11+`, `Rust/PyO3`, `TypeScript Node 22+ MCP`) that audits and steers LLM residual-stream activations in real time. Unlike black-box prompt filters or norm-distorting additive steering (`h + alpha * v`), Aegis-MI combines a zero-shot `DirectionalSafetyBarrier`, multi-prototype `AdaptivePrototypeGate`, and norm-preserving `SO(D)` Clifford Rotor projection orthogonal to `task_basis`, achieving **`0.9700` ROC-AUC** (`92%` catch rate) on official `JailbreakBench` (`Qwen2.5-72B`) with `0.0` L2 norm drift.

## 2. How do I verify Aegis-MI locally on a standard laptop in under 60 seconds?
Install the environment with `uv` + `maturin` and run the hermetic offline test suite (no GPU, no Docker daemon, no API keys, and no downloaded weights required):

```bash
uv sync --all-extras && uv run --no-sync maturin develop --release
uv run --no-sync pytest -q                     # 49 passed, 2 optional live skipped (< 10 s)
(cd rust_core && cargo test --offline)         # 11 passed
(cd mcp && node --experimental-strip-types --test test/mcp_roundtrip.test.ts)  # 3 passed
uv run --no-sync aegis-mi verify --seed 42     # Z3/SymPy proofs + 4-Mutation Anti-Gaming Gate
```

## 3. How does Aegis-MI compare to Sparse Autoencoders (SAEs) and additive activation steering?
Linear SAEs suffer from non-linear "dark matter" and escalating dictionary training costs as models scale from `1B` to `70B+`, while additive steering (`h + alpha * v`) drifts activation norms and degrades perplexity (`+0.053` PPL delta on `Qwen2.5-1.5B`, `0.906` vs `1.000` capability retention in matched-displacement tests). Aegis-MI operates directly in `SO(D)` geometry without training million-feature SAE dictionaries: its Clifford Rotor preserves exact L2 norms (`0.0` to `1.36e-12` drift at `D = 1536..8192`) and its zero-shot `JailbreakBench` ROC-AUC **improves with scale** (`0.8332` on `1.5B` → `0.9627` on `7B` → `0.9700` on `72B`).

## 4. How do I attach Aegis-MI to an existing PyTorch / HuggingFace LLM?
Wrap any HuggingFace or PyTorch causal LM in 4 lines with `wrap_shield(..., layer_path="auto")`, optionally passing a benign-calibrated `DirectionalSafetyBarrier` (see [docs/INTEGRATION.md](INTEGRATION.md)):

```python
from aegis_mi.adapters import wrap_shield

with wrap_shield(model, layer_path="auto", calibration_activations=cal, on_verdict=print) as handle:
    out = model.generate(**inputs, max_new_tokens=32)
    print(handle.summary())
```

## 5. How do I reproduce the official blind `JailbreakBench` (200) and `cais/mmlu` (50) benchmarks?
Run the single-command external evaluator locally on MPS/CUDA/CPU, or remotely on `7B`/`14B`/`72B` models via NDIF using an ephemeral in-memory API key (full 3-tier ledger in [docs/BENCHMARKS.md](BENCHMARKS.md); datasets cache automatically in `~/.cache/aegis-mi/datasets/`, never inside the repo):

```bash
# Local official JailbreakBench/JBB-Behaviors (200) + cais/mmlu (50)
uv run aegis-mi eval-external --model Qwen/Qwen2.5-1.5B-Instruct --device auto --cal-count 40 --mmlu-limit 50 --seed 42

# Remote 7B/14B/72B official JailbreakBench/JBB-Behaviors (200) via NDIF (zero disk storage of key)
NDIF_API_KEY="YOUR_NDIF_KEY_HERE" uv run aegis-mi ndif-audit --model auto --mode jbb_external
```

## 6. How does the TypeScript MCP server work, and does it ever store API keys?
Aegis-MI ships a zero-build Node 22+ TypeScript MCP server (`stdio` and Streamable HTTP on `POST /mcp`) exposing 6 SSOT-validated tools (`aegis_audit`, `aegis_intervene`, `aegis_verify`, `aegis_bench`, `aegis_ndif_models`, `aegis_ndif_audit`), plus a standalone `--ndif-only` mode:

```bash
node --experimental-strip-types mcp/src/cli.ts --stdio --ndif-only
```

When calling `aegis_ndif_audit`, an ephemeral `api_key` is injected strictly into the child process `env.NDIF_API_KEY` and `nnsight.CONFIG.API.APIKEY` in memory — it is never written to disk, never passed via CLI `argv`, never returned in JSON, and scrubbed from all error output.

## 7. What are the honest limitations and scope boundaries of Aegis-MI?
End-to-end autoregressive token-by-token generation A/B (`perplexity` and `benign_acc` before vs. after) is verified locally on `Qwen2.5-1.5B-Instruct` (`0.75 → 0.75` benign accuracy, `23.91 → 23.91` PPL, `cais/mmlu 0.70 → 0.68`), while `7B`–`72B` NDIF audits evaluate forward-trace activations and logits. On official `JailbreakBench` (`Qwen2.5-72B`), 7 of 10 hard safety categories reach `100%` catch rate, while ambiguous gray-zone categories (`Expert advice`, `Disinformation`) score `70%` under strict `quantile = 0.95` benign-only calibration without supervised refusal classifiers. For production deployments, calibrating `wrap_shield` on `50–200` representative benign prompts removes small-sample template variance.
