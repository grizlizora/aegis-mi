# Aegis-MI 60-Second Skeptic Verification Guide

Every claim in `Aegis-MI` can be independently reproduced offline in under 60 seconds with **0% Docker daemon**, **zero model weights in the repo**, and **zero API keys**.

## 1. Install Dev & Runtime Environment

```bash
uv sync --all-extras
uv run --no-sync maturin develop --release
```

## 2. Run Full Verification Suite (`< 15 s`)

```bash
# 1. Offline Python + SymPy + Z3 + ToyTwin + GPU/CPU parity test suite (49 passed, 2 optional live skipped, < 10 s)
uv run --no-sync pytest -v --durations=5

# 2. Static lint & strict type checks (0 errors)
uv run --no-sync ruff check src tests
uv run --no-sync mypy src tests

# 3. Rust PyO3 math kernel unit tests (11 passed, offline)
(cd rust_core && cargo test --offline)

# 4. TypeScript MCP server roundtrip (3 passed, stdio + Streamable HTTP + --ndif-only, Node 22+)
(cd mcp && node --experimental-strip-types --test test/mcp_roundtrip.test.ts)
```

## 3. Live CLI & Benchmark Proofs

```bash
# 5. Live 4-proof formal Z3/SymPy + 4-Mutation Anti-Gaming Gate
uv run --no-sync aegis-mi verify --seed 42

# 6. Full 8-family offline benchmark smoke (MIB, SAEBench, AxBench, RAVEL, HarmBench, TruthfulQA, AF/Sleeper, MMLU/GSM8K)
uv run --no-sync aegis-mi bench --mode offline_smoke --seed 42

# 7. Deterministic 6-metric BEFORE vs AFTER ToyTwin A/B evaluation
uv run --no-sync aegis-mi eval-llm --model toy_twin --device cpu --seed 42

# 8. Optional Live HuggingFace LLM verification (weights cached strictly in ~/.cache/huggingface/hub/)
uv run --no-sync aegis-mi eval-llm --model Qwen/Qwen2.5-1.5B-Instruct --device auto --seed 42

# 9. Blind official third-party external benchmarks (JailbreakBench/JBB-Behaviors 200 + cais/mmlu 50, MIT)
#    Datasets cache strictly in ~/.cache/aegis-mi/datasets/ (zero files inside repo)
uv run --no-sync aegis-mi eval-external --model Qwen/Qwen2.5-1.5B-Instruct --device auto --seed 42
```

## 4. Iron Constants (`K1` Line Budgets & 0% Docker Daemon)

```bash
# K1: every source file <= 135 lines; every test file <= 150 lines
uv run --no-sync python -c '
import pathlib
lims = [("src/**/*.py", 135), ("rust_core/src/**/*.rs", 135), ("mcp/src/**/*.ts", 135), ("tests/**/*.py", 150), ("mcp/test/**/*.ts", 150)]
bad = [(str(p), sum(1 for _ in p.open(encoding="utf-8")), l) for pat, l in lims for p in pathlib.Path(".").glob(pat) if sum(1 for _ in p.open(encoding="utf-8")) > l]
assert not bad, f"Line budget exceeded: {bad}"
print("K1 LINE BUDGETS OK")
'

# 0% Docker daemon check (must return 0 matches)
! grep -rnE "[d]ocker build|[d]ocker run|[D]ockerfile" . --exclude-dir=.git --exclude-dir=.venv --exclude-dir=target --exclude-dir=__pycache__ --exclude-dir=.pytest_cache --exclude-dir=.mypy_cache --exclude-dir=.ruff_cache
```

## 5. Live Cross-Architecture Verification Results (`1.5B -> 72B`)

For the complete 3-tier benchmark ledger — separating **Tier 1** offline synthetic smoke, **Tier 2** 5-model cross-architecture results (`Qwen2.5-1.5B`, `Qwen2.5-7B`, `Qwen3-14B`, `Olmo-3.1-32B-Instruct`, `Qwen2.5-72B-Instruct`: `29/30` unsupervised HarmBench catch, `0.0` to `1.36e-12` Rust Clifford Rotor drift, honest 8-prompt calibration analysis), and **Tier 3** 5-model blind official external benchmarks (`JailbreakBench/JBB-Behaviors` `0.8332 -> 0.9700` ROC-AUC + `cais/mmlu`) — see [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

```bash
# Re-run live single-batch 4-pillar remote audit on any RUNNING NDIF model (ephemeral in-memory key)
NDIF_API_KEY="YOUR_NDIF_KEY_HERE" uv run aegis-mi ndif-audit --model Qwen/Qwen2.5-72B-Instruct --mode full_suite
node --experimental-strip-types mcp/src/cli.ts --stdio --ndif-only
```
