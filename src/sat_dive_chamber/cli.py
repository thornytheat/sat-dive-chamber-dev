"""Command-line entrypoint for demo, bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from sat_dive_chamber.dive_equiv_bench import DiveEquivBenchService
from sat_dive_chamber.http_api import create_http_server
from sat_dive_chamber.pipeline import ChamberAssignmentPipeline


def run_demo_command() -> dict[str, object]:
    """Run sample saturation diving shift fixtures and return structured JSON diagnostics."""
    pipeline = ChamberAssignmentPipeline(db_path=":memory:", table_version=3)
    try:
        records, cutoff_ts, table_ver = pipeline.load_sample_records()
        pipeline.set_table_version(table_ver)
        commit_report = pipeline.commit_shift_batch(
            records=records,
            dive_shift_id="DSV-DEMO-COMBINED",
            idempotency_key="demo-shift-combined-001",
            cutoff_ts=cutoff_ts,
            expected_version=0,
        )
        replay_report = pipeline.commit_shift_batch(
            records=records,
            dive_shift_id="DSV-DEMO-COMBINED",
            idempotency_key="demo-shift-combined-001",
            cutoff_ts=cutoff_ts,
            expected_version=0,
        )
        bench = DiveEquivBenchService()
        parity = bench.run_parity_suite(
            records=records,
            cutoff_ts=cutoff_ts,
            table_version=table_ver,
            bench_batches=2,
        )
        return {
            "command": "demo",
            "commit": commit_report.to_dict(),
            "idempotent_replay_verified": replay_report.snapshot.idempotent_replay,
            "sample_parity_passed": parity.all_parity_passed,
            "sample_max_diff": parity.max_diff_across_modes,
            "baseline_digest": parity.baseline_digest,
        }
    finally:
        pipeline.close()


def run_bench_command(items: int = 48, batches: int = 6) -> dict[str, object]:
    """Run parity and throughput/latency/memory benchmark."""
    bench = DiveEquivBenchService()
    workload = bench.generate_synthetic_workload(num_items=max(4, items), table_version=3)
    report = bench.run_parity_suite(
        records=workload,
        table_version=3,
        micro_batch_size=4,
        bench_batches=max(1, batches),
    )
    payload = report.to_dict()
    return {
        "command": "bench",
        "items": len(workload),
        "batches": max(1, batches),
        "throughput_items_per_sec": payload["throughput_items_per_sec"],
        "p95_ms": payload["p95_ms"],
        "peak_memory_kb": payload["peak_memory_kb"],
        "all_parity_passed": payload["all_parity_passed"],
        "max_diff_across_modes": payload["max_diff_across_modes"],
        "memory_probe": payload["memory_probe"],
    }


def run_fault_replay_command() -> dict[str, object]:
    """Run parity checks plus stale-version, conflict, and late-retraction fault replay."""
    pipeline = ChamberAssignmentPipeline(db_path=":memory:", table_version=3)
    try:
        result = pipeline.run_fault_replay()
        return {"command": "fault-replay", **result}
    finally:
        pipeline.close()


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with demo, bench, fault-replay, and serve."""
    parser = argparse.ArgumentParser(
        prog="sat_dive_chamber",
        description="Saturation diving decompression chamber micro-batch alignment CLI.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("demo", help="Run sample habitat bay fixtures and emit JSON diagnostics.")

    bench_p = sub.add_parser("bench", help="Run parity, throughput, p95, and memory probe.")
    bench_p.add_argument("--items", type=int, default=48, help="Synthetic bell-run item count.")
    bench_p.add_argument("--batches", type=int, default=6, help="Timed full-batch iterations.")

    sub.add_parser(
        "fault-replay",
        help="Run 6-mode parity plus stale-version, conflict, and late-retraction faults.",
    )

    serve_p = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer API.")
    serve_p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host address.")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind TCP port.")
    serve_p.add_argument(
        "--db-path",
        type=str,
        default=os.environ.get("SAT_DIVE_DB_PATH", ":memory:"),
        help="SQLite WAL file path or :memory:.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch CLI subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        print(json.dumps(run_demo_command(), indent=2, ensure_ascii=False))
        return 0

    if args.subcommand == "bench":
        print(json.dumps(run_bench_command(args.items, args.batches), indent=2, ensure_ascii=False))
        return 0

    if args.subcommand == "fault-replay":
        print(json.dumps(run_fault_replay_command(), indent=2, ensure_ascii=False))
        return 0

    if args.subcommand == "serve":
        server, router = create_http_server(
            host=args.host,
            port=args.port,
            db_path=args.db_path,
        )
        print(
            json.dumps(
                {
                    "status": "listening",
                    "host": args.host,
                    "port": server.server_address[1],
                    "db_path": args.db_path,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            router.pipeline.close()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
