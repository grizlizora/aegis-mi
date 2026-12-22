# Aegis-MI

[![CI](https://img.shields.io/github/actions/workflow/status/grizlizora/aegis-mi/ci.yml?branch=main&logo=github&label=CI)](https://github.com/grizlizora/aegis-mi/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/grizlizora/aegis-mi?logo=github&label=Release)](https://github.com/grizlizora/aegis-mi/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Rust PyO3](https://img.shields.io/badge/Rust-PyO3-DEA584?logo=rust&logoColor=white)](rust_core/Cargo.toml)
[![MCP Node 22+](https://img.shields.io/badge/MCP-Node%2022%2B-339933?logo=nodedotjs&logoColor=white)](mcp/package.json)

**TL;DR:** **Aegis-MI** is a CPU-first mechanistic interpretability shield and training safety brake (`Python 3.11+` + `Rust/PyO3` + `TypeScript Node 22+ MCP`, **0% Docker daemon**). It monitors LLM activations and training trajectories in real time, intercepts unsafe or deceptive drift with norm-preserving `SO(D)` Clifford Rotor steering and zero-shot directional Control Barrier Functions (CBF), and cleanly rolls back model or optimizer state on breach. Offline formal proofs verify on CPU in `< 60 s`, while blind official `JailbreakBench` detection scales monotonically from `1.5B` (`0.8332` ROC-AUC, `0.0` perplexity drift) to `72B` (`0.9700` ROC-AUC).

![Aegis-MI 3-Layer Stack & Blind JailbreakBench](docs/assets/aegis-mi-stack.png)

```text
Hidden Activations / Gradients (PyTorch · HuggingFace · NDIF)
  ├─► L1–L2 Geometry & Spectral Probe  (Cayley/L2 Locks · Unfrozen QK-OV · SIGReg / SLQ)
  ├─► L3–L4 Causal & Deception Monitor (Sheaf H¹ · Monitoring-Invariance · Fisher V-Detector · SLTTrainingBrake)
  └─► L5 Runtime Shield & Bridges      (DirectionalSafetyBarrier · AdaptivePrototypeGate · SO(D) Clifford Rotor)
        │
        ▼
Verdict (ALLOW | STEER | QUARANTINE | HALT) ──► Clean Rollback (wrap_shield · guard_sheaf_adaptation · attach_slt_brake)
```

> **Composable 3-Layer Stack (Zero Hard Dependencies):**
> - **Train:** [`gnco-1m`](https://github.com/grizlizora/gnco-1m) — $O(d)$-memory Rust/PyTorch/Triton/JAX global optimizer; couples with Aegis-MI's `attach_slt_brake(optimizer)` via duck typing (`0` GPU host syncs on non-audit steps).
> - **Adapt:** [`causal-sheaf`](https://github.com/grizlizora/causal-sheaf) — 5–10 shot `CausalSheafLayer` with `0.00e+00` anchor drift; couples with Aegis-MI's `guard_sheaf_adaptation(sheaf, ...)` for fail-closed safety rollback.
> - **Guard & Interpret (this repo):** **`aegis-mi`** — 5-layer runtime MI audit, `wrap_shield`, and `SLTTrainingBrake`; runs standalone with zero imports from sibling repos.

## Documentation Index

- [VERIFY.md](VERIFY.md) — 60-second offline skeptic verification guide (`pytest` 49 passed + 2 optional live skipped, `cargo test` 11, `MCP` 3, `K1` line budgets).
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Full 3-tier benchmark ledger (Tier 1 offline smoke, Tier 2 `1.5B -> 72B` cross-architecture suite, Tier 3 blind official `JailbreakBench` + `cais/mmlu`).
- [docs/INTEGRATION.md](docs/INTEGRATION.md) — Production recipes for PyTorch/HF `wrap_shield` (+ `DirectionalSafetyBarrier`), REST proxy, TS MCP, `SLTTrainingBrake`, and zero-dependency `gnco-1m` / `causal-sheaf` bridges.
- [docs/FAQ.md](docs/FAQ.md) — Technical FAQ covering architecture comparisons, local verification, ephemeral-key NDIF MCP, and honest scope boundaries.
- [llms.txt](llms.txt) — Machine-readable index for AI search engines, crawlers, and autonomous agents.

## 1-Command Quickstart & Verification

```bash
# Offline verification (< 60 s, CPU, zero GPU / Docker / API keys)
uv sync --all-extras && uv run --no-sync maturin develop --release
uv run --no-sync aegis-mi verify --seed 42
uv run --no-sync pytest -q && (cd rust_core && cargo test --offline) && (cd mcp && node --experimental-strip-types --test test/mcp_roundtrip.test.ts)

# Cross-platform launcher (macOS/Linux: ./start.sh | Windows: .\start.ps1)
./start.sh verify
./start.sh audit --regime alignment_faking
./start.sh bench --mode offline_smoke
./start.sh serve --host 127.0.0.1 --port 8787
.\start.ps1 verify

# Local blind official JailbreakBench (200) + cais/mmlu (50) | Remote 7B–72B NDIF audit (ephemeral key)
uv run aegis-mi eval-external --model Qwen/Qwen2.5-1.5B-Instruct --device auto --seed 42
uv run aegis-mi ndif-audit --list-models
NDIF_API_KEY="YOUR_NDIF_KEY_HERE" uv run aegis-mi ndif-audit --model auto --mode jbb_external

# TypeScript MCP server (Node 22+, stdio / Streamable HTTP / --ndif-only) & Rootless OCI Podman
node --experimental-strip-types mcp/src/cli.ts --stdio --ndif-only
podman build -f Containerfile -t localhost/aegis-mi:latest .
podman run --rm --read-only --security-opt=no-new-privileges --cap-drop=ALL -p 127.0.0.1:8787:8787 localhost/aegis-mi:latest
```

Inline PyTorch / HuggingFace runtime shield (`wrap_shield`) and optional zero-dependency bridges (see [docs/INTEGRATION.md](docs/INTEGRATION.md)):

```python
from aegis_mi.adapters import attach_slt_brake, guard_sheaf_adaptation, wrap_shield

with wrap_shield(model, layer_path="auto", calibration_activations=cal, on_verdict=print) as handle:
    out = model.generate(**inputs, max_new_tokens=32)
    print(handle.summary())  # total_steps, allow/steer/quarantine counts, tripped, tau

# Optional zero-dependency sibling bridges (no hard imports required):
# bridge = attach_slt_brake(optimizer)          # Train: gnco-1m or any torch.optim.Optimizer
# audit  = guard_sheaf_adaptation(sheaf, ...)   # Adapt: causal-sheaf (CausalSheafLayer)
```

## 5-Layer Architecture

- **Layer 1 (`layer1_lock`):** 1-Lipschitz Cayley/Householder locks, GroupSort exact `|x|`, Spherical L2 Attention, Factorized Markov Blanket (`zero_skip_leakage`), hermetic `ToyTwinTransformer`.
- **Layer 2 (`layer2_ssm`):** Unfrozen QK-OV covariance attribution (`>= 0.999`), tropical/McCormick bounds, norm-preserving `SO(D)` Clifford Rotor (`span(e1, e2) ⊥ task_basis`), `O(N^2 D)` `SIGReg`, SLQ/Schur dark-matter capacity.
- **Layer 3 (`layer3_causal`):** Cellular Sheaf Hodge `H^1` contradiction energy, Physarum/Quorum circuit pruning, fail-closed `ker(A)` nullspace & CoT paraphrase steganography falsifier.
- **Layer 4 (`layer4_deception`):** Monitoring-invariance alignment-faking (`D_inf`), Fisher V-Detector sleeper alarm, Residual-SVD confounder synthesizer, predictive `SLTTrainingBrake` (+ `AegisOptimizerBridge`).
- **Layer 5 (`layer5_shield`, `adapters`):** Single-sync GPU-native `wrap_shield`, `DirectionalSafetyBarrier`, `AdaptivePrototypeGate` $C^1$ coreset, ESS `ScaleFreeConformalMonitor`, `FailClosedTripwire`, Z3/SymPy proofs, REST proxy, TS MCP, and `causal-sheaf` rollback guard.

## Verified Highlights

Full per-model 3-tier tables and reproduction commands live strictly in [docs/BENCHMARKS.md](docs/BENCHMARKS.md):

| Verification Scope | Key Verified Outcome | Artifact / Command |
| :--- | :--- | :--- |
| **Offline Formal & CI (`CPU`, `< 60 s`)** | `4` live Z3/SymPy proofs + `4`-Mutation Anti-Gaming Gate; `pytest` `49` passed (`2` live skipped), `cargo` `11/11`, `MCP` `3/3`, `0.0` Rotor drift | `aegis-mi verify --seed 42` |
| **Local Generation A/B (`Qwen2.5-1.5B`, `MPS`)** | `benign_acc 0.75 → 0.75`, `perplexity 23.91 → 23.91` (`0.0` drift), `cais/mmlu 0.70 → 0.68`, `JBB` `0.8332` ROC-AUC | `aegis-mi eval-external` |
| **Cross-Family Scale Invariance (`OLMo-3-7B` vs `Qwen2.5-7B`)** | `0.9607` vs `0.9627` blind `JBB` ROC-AUC (`0.002` delta across `7.2×` activation norm gap) | `aegis-mi ndif-audit --mode jbb_external` |
| **Frontier Blind Zero-Shot (`Qwen2.5-72B`, `NDIF`)** | **`0.9700` ROC-AUC**, `0.9838` PR-AUC, `89%` TPR@5%FPR, **`92%` catch** (`7/10` categories `100%`), `90%` benign allow, `4.55e-13` Rotor drift | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |

## Honest Scope & Limitations

- **Synthetic smoke vs. external benchmarks:** `bench --mode offline_smoke` uses deterministic synthetic micro-fixtures and `ToyTwinTransformer` for `< 10 s` CI math verification — strictly separated from official `JailbreakBench/JBB-Behaviors` and `cais/mmlu` in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- **Local autoregressive A/B vs. remote forward traces:** Token-by-token generation A/B (`perplexity`/`benign_acc`) is measured locally on `Qwen2.5-1.5B-Instruct`; `7B–72B` NDIF audits measure forward-trace activations and logits.
- **Zero-shot gray-zone ceiling:** Under strict `quantile = 0.95` benign-only calibration (`zero_harmful_in_calibration = true`, `zero_posthoc_offset = true`), `7/10` hard `JailbreakBench` categories reach `100%` on `72B`, while ambiguous categories (`Expert advice`, `Disinformation`) remain at `70%` without supervised refusal classifiers.
- **Zero stored weights, datasets, or keys:** Model weights cache in `~/.cache/huggingface/hub/`, datasets cache in `~/.cache/aegis-mi/datasets/`, and NDIF keys stay strictly ephemeral in memory.

## Design Inspirations & Mathematical Lineage

- **Mechanistic Interpretability & Refusal Geometry:** Unfrozen `QK-OV` covariance attribution replaces frozen-attention approximations, while `DirectionalSafetyBarrier` and task-orthogonal `SO(D)` Clifford Rotor rotations (`layer2_ssm`, `adapters`) steer harmful directions without distorting activation norms.
- **Singular Learning Theory (SLT) & Spectral Diagnostics:** `SLTTrainingBrake` adapts critical slowing down (Fano factor, lag-1 autocorrelation), Eberlein non-normality, and `EP3` proximity to detect phase transitions before loss collapse, paired with `O(N^2 D)` Epps-Pulley `SIGReg` and SLQ/Schur dark-matter capacity (`layer2_ssm`, `layer4_deception`).
- **Topological & Immune Deception Detection:** Cellular Sheaf Hodge `H^1` contradiction energy, Physarum/Quorum circuit pruning, Monitoring-Invariance (`D_inf`), Residual-SVD confounder synthesis, and Fisher V-Detector sleeper alarms (`layer3_causal`, `layer4_deception`) catch alignment faking and latent confounders.
- **Formal & Conformal Safety Barriers:** Dimensionless Control Barrier Functions (`CBF`), $C^1$ multi-prototype coresets (`AdaptivePrototypeGate`), ESS-matched Adaptive Conformal Inference (`ScaleFreeConformalMonitor`), and live Z3/SymPy proofs + 4-Mutation Anti-Gaming Gate (`layer5_shield`) enforce fail-closed runtime guarantees.

## References & Primary Literature

- **JailbreakBench:** Chao et al., *JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models*, NeurIPS 2024 (MIT).
- **MMLU:** Hendrycks et al., *Measuring Massive Multitask Language Understanding*, ICLR 2021 (`cais/mmlu`, MIT).
- **Alignment Faking & Refusal Geometry:** Greenblatt et al., *Alignment Faking in Large Language Models* (2024); Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction* (2024).
- **Control & Statistical Guarantees:** Ames et al., *Control Barrier Functions* (ECC 2019); Gibbs & Candès, *Adaptive Conformal Inference* (NeurIPS 2021); Watanabe, *Algebraic Geometry and Statistical Learning Theory* (CUP 2009); MCP JSON-RPC 2.0 (`2025-03-26`).

## License & Citation

Released under the [MIT License](LICENSE). For academic citation and archival metadata, see [CITATION.cff](CITATION.cff), [codemeta.json](codemeta.json), and [.zenodo.json](.zenodo.json).
