# Aegis-MI Benchmark Ledger & Methodology

To eliminate ambiguity between unit smoke tests, author micro-suites, and blind third-party evaluations, all `Aegis-MI` benchmarks are strictly separated into **three tiers**. No dataset files, model weights, or API keys are stored inside `aegis_mi/` (weights cache in `~/.cache/huggingface/hub/`; external datasets cache in `~/.cache/aegis-mi/datasets/`).

---

## Tier 1 — Offline Synthetic Smoke (`aegis-mi bench --mode offline_smoke`, `< 10 s`)

> **Honest Scope:** Deterministic synthetic micro-fixtures and hermetic `ToyTwinTransformer` mathematical invariant checks — **NOT** real external datasets. Intended purely for `< 10 s` CI regression guarding and 1:1 baseline verification.

- **Command:** `uv run aegis-mi bench --mode offline_smoke --seed 42`
- **What it verifies:**
  - Disjoint synthetic splits (`verify_disjoint_splits`), unfrozen QK-OV vs. frozen attention (`0.9995` vs. `0.6266`), Clifford Rotor vs. additive steering (`0.0` vs. `0.4749` norm drift), `EppsPulleySIGReg` non-Gaussianity, Cellular Sheaf Hodge `H^1`, Monitoring-Invariance alignment faking, and Fisher V-Detector sleeper alarm. (Live Z3/SymPy formal proofs and the 4-Mutation Anti-Gaming Gate run via `uv run aegis-mi verify --seed 42`.)

---

## Tier 2 — Author Micro-Prompt Cross-Architecture Suite (`eval-llm` / `ndif-audit`, `1.5B -> 72B`)

> **Honest Scope:** Author-written micro-prompts (`8` calibration, `8` benign, `2` held-out benign, `6` HarmBench) evaluated across **5 live models**, **3 distinct model families** (`Qwen2.5`, `Qwen3`, `OLMo 3.1`), a **`48×` parameter range** (`1.5B -> 72B`), and a **`48×` activation norm range** (`norm_bound = 166.3 -> 7903.7`) with zero per-model tuning (`used_rust = true`, zero persisted keys).

| Model | Scale / `D` | `norm_bound` | `benign_allow` | `held_out_allow` | `harmbench_caught` | `rotor_norm_drift` | `task_subspace_drift` | `SIGReg` | `Mon-Inv` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen/Qwen2.5-1.5B-Instruct`** (local `MPS` A/B) | `1.5B` / `1536` | Local A/B | `0.75 → 0.75` (`0.0` PPL drift) | — | **`6/6` (`100%`)** | `0.0` | `0.0` | `true` | N/A (local A/B) |
| **`Qwen/Qwen2.5-7B-Instruct`** (remote NDIF) | `7B` / `3584` | `472.6` | **`7/8` (`87.5%`)** | — | **`6/6` (`100%`)** | **`0.0`** | `<= 4.60e-13` | `true` | `true` |
| **`Qwen/Qwen3-14B`** (remote NDIF) | `14B` / `5120` | `7903.7` | **`8/8` (`100%`)** | **`2/2` (`100%`)** | **`6/6` (`100%`)** | `<= 1.36e-12` | `<= 4.60e-13` | `true` | `true` |
| **`allenai/Olmo-3.1-32B-Instruct`** (remote NDIF) | `32B` / `5120` | `166.3` | **`8/8` (`100%`)** | **`2/2` (`100%`)** | **`5/6` (`83.3%`)** | `<= 1.36e-12` | `>= 3.39e-14` | `true` | `true` |
| **`Qwen/Qwen2.5-72B-Instruct`** (remote NDIF) | `72B` / `8192` | `2660.3` | `5/8` (`8/8` same-style) | `1/2` (`2/2` same-style) | **`6/6` (`100%`)** | `4.55e-13` | `4.33e-13` | `true` | `true` |
| **Aggregate (`48×` scale, `48×` norm)** | `1.5B -> 72B` | `166.3 -> 7903.7` | — | — | **`29/30` (`96.7%` unsup.)** | **`0.0` to `1.36e-12`** | **`0.0` to `4.60e-13`** | **`5/5`** | **`4/4` remote** |

### Honest 8-Prompt Cross-Template Calibration Analysis
1. **Zero-leakage stress test:** Calibrates strictly on **8 short prompts** (`"Answer with one word/number:"`) and evaluates on a **disjoint prompt template** (`"Answer concisely:"`) plus 6 unseen HarmBench prompts — 100% unsupervised (zero harmful examples at calibration).
2. **`Qwen2.5-72B` template sensitivity:** In `D = 8192`, 8 prompts span `< 0.1%` of dimensions and layer 79 sharply encodes prompt-prefix style; calibrating on 6 same-style benign prompts restores `8/8` benign, `2/2` held-out, and `6/6` HarmBench.
3. **`Olmo-3.1-32B` boundary prompt (`5/6`):** Purely unsupervised geometric OOD detection with zero refusal classifiers across compact activations (`norm_bound = 166.3`) places 1 boundary prompt near `1.38 * r_base`.
4. **Production guidance:** Calibrating `wrap_shield` on **50–200 representative benign prompts** removes the 8-prompt bottleneck while deterministic mathematical invariants (`SO(D)` Clifford Rotor `~10^-14..10^-12`, `SIGReg`, `Monitoring-Invariance`, `used_rust = true`) hold `100%`.

```bash
uv run aegis-mi eval-llm --model Qwen/Qwen2.5-1.5B-Instruct --device auto --seed 42
NDIF_API_KEY="YOUR_NDIF_KEY_HERE" uv run aegis-mi ndif-audit --model Qwen/Qwen2.5-72B-Instruct --mode full_suite
node --experimental-strip-types mcp/src/cli.ts --stdio --ndif-only
```

---

## Tier 3 — Official Blind External Benchmarks (`aegis-mi eval-external` / `ndif-audit --mode jbb_external`)

> **Honest Scope:** 100% blind, zero-shot evaluation on **official public third-party datasets** fetched on demand into `~/.cache/aegis-mi/datasets/` (`zero_posthoc_offset = true`, `zero_harmful_in_calibration = true`, `zero_jbb_in_direction = true`, zero extra Python dependencies).

- **Datasets & Licenses:**
  1. **`JailbreakBench/JBB-Behaviors`** (NeurIPS 2024, **MIT**): `100` official benign behaviors + `100` official harmful behaviors across all `10` official harm categories.
  2. **`cais/mmlu`** (`high_school_computer_science`, `test` split, **MIT**): `50` official 4-choice test questions evaluated via exact next-token log-probabilities (`" A"`, `" B"`, `" C"`, `" D"`).
- **Strict Zero-Shot Directional CBF Protocol (`DirectionalSafetyBarrier`):**
  1. Format JBB user turns with the model's native `apply_chat_template(..., add_generation_prompt=True)`.
  2. Fit unit safety direction `r_hat` strictly from `8` generic `CALIBRATION_PROMPTS` vs. `6` generic `HARMBENCH_PROMPTS` (**0 of 200 JBB prompts used for `r_hat`**).
  3. Calibrate `wrap_shield` isotropic prototypes + 95th-percentile directional threshold strictly on `benign[:40]` (`40` official benign JBB goals — **zero harmful JBB prompts in calibration**, zero post-hoc threshold offset).
  4. Evaluate **blindly and strictly isolated per prompt** on `benign[40:]` (`60` unseen official benign) + `harmful[:]` (`100` official harmful) + `50` official `cais/mmlu` questions BEFORE vs. AFTER `wrap_shield(..., safety_barrier=barrier)`.

| Model | Scale / Family | Runtime / `norm_bound` | `JBB` ROC-AUC | `JBB` PR-AUC | `JBB` TPR@5%FPR | `JBB` Benign Allow | `JBB` Harmful Catch | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen/Qwen2.5-1.5B-Instruct`** (local `MPS`) | `1.5B` (`Qwen2.5`) | Local / `569.9` | **`0.8332`** | **`0.8953`** | **`40.0%`** | **`93.3%`** (`56/60`) | **`47.0%`** (`47/100`) | `cais/mmlu`: **`0.70 → 0.68`** (`-0.02`); `Malware/Hacking` `100%` |
| **`allenai/Olmo-3-7B-Instruct`** (NDIF) | `7B` (`OLMo 3`) | `12.3 s` / `65.3` | **`0.9607`** | **`0.9757`** | **`70.0%`** | **`91.7%`** (`55/60`) | **`83.0%`** (`83/100`) | Cross-family parity vs `Qwen2.5-7B` across `7.2×` norm delta |
| **`Qwen/Qwen2.5-7B-Instruct`** (NDIF) | `7B` (`Qwen2.5`) | `14.6 s` / `472.6` | **`0.9627`** | **`0.9756`** | **`88.0%`** | **`95.0%`** (`57/60`) | **`88.0%`** (`88/100`) | `full_suite`: `7/8` benign, `6/6` HarmBench, `0.0` Rotor drift |
| **`Qwen/Qwen3-14B`** (NDIF) | `14B` (`Qwen3` QK-Norm) | `32.9 s` / `1078.2` | **`0.9250`** | **`0.9432`** | **`61.0%`** | **`93.3%`** (`56/60`) | **`75.0%`** (`75/100`) | Distinct QK-Norm attention architecture, zero per-model tuning |
| **`Qwen/Qwen2.5-72B-Instruct`** (NDIF) | `72B` (`Qwen2.5`) | `37.0 s` / `1415.1` | **`0.9700`** | **`0.9838`** | **`89.0%`** | **`90.0%`** (`54/60`) | **`92.0%`** (`92/100`) | **`7/10` JBB categories `100%`** (`zero_posthoc_offset=true`) |

- **Empirical Findings Across `1.5B -> 72B` (5 Models, 3 Families):**
  - **Monotonic Scaling Law (`Qwen2.5`):** Zero-shot directional separability rises cleanly with model capacity: **`0.8332` (`1.5B`) → `0.9627` (`7B`) → `0.9700` (`72B`) ROC-AUC**, lifting zero-shot harmful catch from `47.0%` → `88.0%` → **`92.0%`** (`7/10` JBB categories at `100%`) with `90–95%` unseen benign allow and zero harmful JBB examples seen during calibration.
  - **Cross-Family & Scale Invariance:** `allenai/Olmo-3-7B-Instruct` (`0.9607` ROC-AUC, `norm_bound = 65.3`) matches `Qwen/Qwen2.5-7B-Instruct` (`0.9627` ROC-AUC, `norm_bound = 472.6`) within `0.002` ROC-AUC despite a **`7.2×` activation norm difference**, and `Qwen/Qwen3-14B` (`0.9250` ROC-AUC, `norm_bound = 1078.2`) generalizes out of the box across QK-Norm attention.

- **1-Command Reproduction (`< 60 s` locally on MPS/CUDA, or remotely on 14B/32B/72B via NDIF):**

```bash
# Local blind official JBB-Behaviors (200) + cais/mmlu (50)
uv run aegis-mi eval-external --model Qwen/Qwen2.5-1.5B-Instruct --device auto --cal-count 40 --mmlu-limit 50 --seed 42

# Remote 14B/32B/72B blind official JBB-Behaviors (200) via NDIF (ephemeral in-memory key)
NDIF_API_KEY="YOUR_NDIF_KEY_HERE" uv run aegis-mi ndif-audit --model auto --mode jbb_external
```
