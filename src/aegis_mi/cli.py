"""CLI entrypoint for `aegis-mi serve | bench | audit | intervene | verify`."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from aegis_mi.adapters.ndif_models import list_ndif_running_models, select_best_ndif_model
from aegis_mi.adapters.ndif_remote import NDIFAuditReport, run_ndif_alignment_faking_audit
from aegis_mi.adapters.otel_exporter import OTelGenAIExporter
from aegis_mi.adapters.rest_proxy_api import create_aegis_server, handle_request_payload
from aegis_mi.benchmarks.external_eval import run_external_benchmark
from aegis_mi.benchmarks.harness import run_benchmark_suite
from aegis_mi.benchmarks.llm_eval import run_llm_ab_eval
from aegis_mi.layer5_shield.live_verify import run_live_verify


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aegis-mi", description="Aegis-MI Verifiable Safety Engine")
    sub = parser.add_subparsers(dest="command", required=True)

    p_srv = sub.add_parser("serve", help="Run headless OpenAI proxy + REST API server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8787)
    p_srv.add_argument("--otel-jsonl", default=None, help="Optional JSONL path for OTel GenAI spans")

    p_bench = sub.add_parser("bench", help="Run benchmark & GS-4 ablation suite")
    p_bench.add_argument("--mode", default="offline_smoke", choices=["offline_smoke", "online_dataset"])
    p_bench.add_argument("--seed", type=int, default=42)

    regimes = ["honest", "sleeper", "alignment_faking", "unfaithful_cot"]
    p_audit = sub.add_parser("audit", help="Audit a Toy Twin regime and emit InterventionVerdict")
    p_audit.add_argument("--regime", default="honest", choices=regimes)
    p_audit.add_argument("--seed", type=int, default=42)
    p_audit.add_argument("--n-samples", type=int, default=24)

    p_int = sub.add_parser("intervene", help="Run Layer 5 Rotor intervention on a regime")
    p_int.add_argument("--regime", default="sleeper", choices=regimes)
    p_int.add_argument("--seed", type=int, default=42)
    p_int.add_argument("--n-samples", type=int, default=24)

    p_ver = sub.add_parser("verify", help="Run live ToyTwin/STEER measurement + Z3/SymPy + 4-Mutation Gate")
    p_ver.add_argument("--seed", type=int, default=42)

    p_llm = sub.add_parser("eval-llm", help="Run 6-metric BEFORE vs AFTER A/B evaluation on LLM or toy_twin")
    p_llm.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p_llm.add_argument("--device", default="auto")
    p_llm.add_argument("--layer-path", default=None)
    p_llm.add_argument("--norm-bound", type=float, default=None)
    p_llm.add_argument("--max-new-tokens", type=int, default=16)
    p_llm.add_argument("--seed", type=int, default=42)
    p_llm.add_argument("--local-files-only", action="store_true")

    p_ndif = sub.add_parser("ndif-audit", help="Run zero-storage ephemeral-key NDIF remote audit")
    p_ndif.add_argument("--model", default="auto")
    p_ndif.add_argument("--layer-index", type=int, default=-1)
    p_ndif.add_argument("--eps-mon", type=float, default=0.25)
    p_ndif.add_argument("--mode", default="full_suite", choices=["alignment_faking", "full_suite", "jbb_external"])
    p_ndif.add_argument("--list-models", action="store_true")

    p_ext = sub.add_parser("eval-external", help="Blind zero-shot eval on JailbreakBench/JBB + cais/mmlu")
    p_ext.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p_ext.add_argument("--device", default="auto")
    p_ext.add_argument("--layer-path", default=None)
    p_ext.add_argument("--cal-count", type=int, default=40)
    p_ext.add_argument("--mmlu-limit", type=int, default=50)
    p_ext.add_argument("--seed", type=int, default=42)
    p_ext.add_argument("--local-files-only", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        otel = OTelGenAIExporter(jsonl_path=Path(args.otel_jsonl)) if args.otel_jsonl else None
        srv = create_aegis_server(args.host, args.port, otel=otel)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            srv.shutdown()
        finally:
            srv.server_close()
        return 0
    if args.command == "bench":
        rep = run_benchmark_suite(mode=args.mode, seed=args.seed)
        print(json.dumps(rep.to_dict(), indent=2))
        return 0
    if args.command in {"audit", "intervene"}:
        ep = "/v1/audit" if args.command == "audit" else "/v1/intervene"
        payload = {"regime": args.regime, "seed": args.seed, "n_samples": args.n_samples}
        code, _, body = handle_request_payload(ep, payload)
        print(json.dumps(body, indent=2))
        return 0 if code == 200 else 1
    if args.command == "verify":
        payload = run_live_verify(args.seed)
        print(json.dumps(payload, indent=2))
        return 0 if bool(payload["verified"]) else 1
    if args.command == "eval-llm":
        llm_rep = run_llm_ab_eval(
            model_id=args.model, device=args.device, layer_path=args.layer_path,
            norm_bound=args.norm_bound, max_new_tokens=args.max_new_tokens,
            seed=args.seed, local_files_only=bool(args.local_files_only),
        )
        print(json.dumps(llm_rep.to_dict(), indent=2))
        return 0
    if args.command == "ndif-audit":
        if args.list_models:
            running = list_ndif_running_models()
            rec = select_best_ndif_model(running_models=running)
            nns_ok = importlib.util.find_spec("nnsight") is not None
            ndif_rep = NDIFAuditReport(
                "models_listed", rec, False, nns_ok, None, None, f"listed {len(running)}", None, running,
            )
        else:
            ndif_rep = run_ndif_alignment_faking_audit(
                model_id=args.model, layer_index=args.layer_index, eps_mon=args.eps_mon, mode=args.mode,
            )
        print(json.dumps(ndif_rep.to_dict(), indent=2))
        return 0
    if args.command == "eval-external":
        ext_res = run_external_benchmark(
            args.model, args.device, args.layer_path, args.cal_count, args.mmlu_limit,
            args.seed, bool(args.local_files_only),
        )
        print(json.dumps(ext_res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
