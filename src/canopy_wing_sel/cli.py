"""Command-line entrypoint for canopy_wing_sel (demo, bench, fault-replay, serve)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from canopy_wing_sel.flare_replay.service import (
    BASE_WINDOW_END,
    BASE_WINDOW_START,
    generate_synthetic_sorties,
    run_full_fault_replay,
    run_throughput_benchmark,
)
from canopy_wing_sel.http_api import run_http_server
from canopy_wing_sel.pipeline import DropzoneSelectionPipeline


def _cmd_demo(args: argparse.Namespace) -> int:
    pipeline = DropzoneSelectionPipeline(db_path=":memory:")
    try:
        records = generate_synthetic_sorties(count=args.records, seed=1425, include_anomalies=True)
        result = pipeline.rank_batch(
            records=records,
            batch_id="demo-dropzone-lift-01",
            window_start_sec=BASE_WINDOW_START,
            window_end_sec=BASE_WINDOW_END,
            microbatch_size=args.batch_size,
            apply_training_step=True,
        )
        summary = {
            "command": "demo",
            "batch_id": result["batch_id"],
            "rule_gen": result["rule_gen"],
            "intake": result["intake"],
            "fence_summary": result["fence_summary"],
            "ranked_candidates": result["ranked_candidates"],
            "checkpoint_version": result["checkpoint_version"],
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    finally:
        pipeline.close()


def _cmd_bench(args: argparse.Namespace) -> int:
    metrics = run_throughput_benchmark(loads=args.loads, batch_size=args.batch_size)
    print(json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _cmd_fault_replay(_args: argparse.Namespace) -> int:
    report = run_full_fault_replay()
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.all_passed else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    run_http_server(host=args.host, port=args.port, db_path=args.db)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="canopy_wing_sel",
        description="Dropzone main canopy wing-loading micro-batch aggregation and ranking engine",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_demo = sub.add_parser("demo", help="Run deterministic dropzone demo batch")
    p_demo.add_argument("--records", type=int, default=25, help="Synthetic sortie count")
    p_demo.add_argument("--batch-size", type=int, default=5, help="Micro-batch slice size")
    p_demo.set_defaults(func=_cmd_demo)

    p_bench = sub.add_parser("bench", help="Run O(N) throughput, P95, and memory benchmark")
    p_bench.add_argument("--loads", type=int, default=600, help="Total sortie records to process")
    p_bench.add_argument("--batch-size", type=int, default=40, help="Records per micro-batch")
    p_bench.set_defaults(func=_cmd_bench)

    p_replay = sub.add_parser("fault-replay", help="Run five-state parity and fault verification")
    p_replay.set_defaults(func=_cmd_fault_replay)

    p_serve = sub.add_parser("serve", help="Start pure stdlib JSON HTTP server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8080, help="Listen port")
    p_serve.add_argument("--db", default=":memory:", help="SQLite database path")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
