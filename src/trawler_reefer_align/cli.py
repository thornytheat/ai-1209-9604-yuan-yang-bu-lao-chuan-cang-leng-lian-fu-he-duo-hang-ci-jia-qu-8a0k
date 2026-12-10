"""Command-line entrypoint supporting demo, bench, fault-replay, and serve."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from trawler_reefer_align.coordinator import FleetRegressionCoordinator
from trawler_reefer_align.fleet_wal_store import OptimisticLockConflictError
from trawler_reefer_align.hold_reconcile_bench import HoldReconcileBench
from trawler_reefer_align.http_api import create_http_server
from trawler_reefer_align.voyage_hold_ingest import (
    FutureWindowLeakError,
    IngestValidationError,
    RawHoldTelemetry,
    VoyageWindowPolicy,
)


def run_demo(db_path: str = ":memory:") -> dict[str, object]:
    """Run an end-to-end fleet demo covering commit, retraction, and version rollback."""
    coord = FleetRegressionCoordinator(db_path=db_path)
    try:
        bench = HoldReconcileBench()
        frames = bench.generate_fleet_frames(item_count=48, seed=101)
        vy1_frames = [f for f in frames[:24]]
        vy2_frames = [f for f in frames[24:]]

        commit1 = coord.submit_voyage_batch("VY-DEMO-01", vy1_frames, idempotency_key="demo-vy1")
        commit2 = coord.submit_voyage_batch("VY-DEMO-02", vy2_frames, idempotency_key="demo-vy2")
        retract_res = coord.retract_voyage("VY-DEMO-02", reason="late_brine_sensor_drift")

        ver2 = coord.publish_calibration_version(
            version_id="cal-v2",
            brine_offset_c=-58.5,
            compressor_gain=1.12,
            ambient_coeff=0.38,
        )
        commit3 = coord.submit_voyage_batch("VY-DEMO-03", vy2_frames, idempotency_key="demo-vy3")
        rollback_res = coord.rollback_to_version("cal-v1", reason="revert_brine_offset_experiment")
        parity = coord.run_parity_check(item_count=60)

        return {
            "command": "demo",
            "commit1_lock_rev": commit1["receipt"]["lock_rev"],
            "commit2_lock_rev": commit2["receipt"]["lock_rev"],
            "retracted_voyage": retract_res["retracted_voyage"],
            "published_version": ver2.version_id,
            "v2_commit_digest": commit3["receipt"]["shard_digest"],
            "rolled_back_to": rollback_res["target_version"]["version_id"],
            "rolled_back_voyages": rollback_res["rolled_back_voyages"],
            "parity_passed": parity["passed"],
            "final_state": coord.get_state_summary(),
        }
    finally:
        coord.close()


def run_fault_replay(db_path: str = ":memory:") -> dict[str, object]:
    """Replay fault scenarios: lock conflict, idempotency, future leak, non-finite, retraction."""
    coord = FleetRegressionCoordinator(db_path=db_path)
    try:
        frames = HoldReconcileBench.generate_fleet_frames(item_count=16, seed=7)
        first = coord.submit_voyage_batch("VY-FLT-01", frames[:8], idempotency_key="flt-key-1")
        replay = coord.submit_voyage_batch("VY-FLT-01", frames[:8], idempotency_key="flt-key-1")

        lock_conflict_caught = False
        try:
            coord.submit_voyage_batch(
                "VY-FLT-02",
                frames[8:],
                idempotency_key="flt-key-2",
                expected_lock_rev=0,
            )
        except OptimisticLockConflictError:
            lock_conflict_caught = True

        future_leak_caught = False
        try:
            coord.submit_voyage_batch(
                "VY-FLT-03",
                [
                    RawHoldTelemetry(
                        voyage_id="VY-FLT-03",
                        vessel_id="TRW-701",
                        hold_slot="HOLD-A1",
                        seq_no=1,
                        epoch_sec=1770099999,
                        hold_status="LADEN",
                        cargo_tons=20.0,
                        brine_temp_c=-60.0,
                        ambient_sea_c=24.0,
                        compressor_duty=0.5,
                        defrost_delta_c=0.5,
                        target_kw=62.0,
                    )
                ],
                idempotency_key="flt-future",
                policy=VoyageWindowPolicy(window_end_sec=1770050000, reject_future=True),
            )
        except FutureWindowLeakError:
            future_leak_caught = True

        nan_rejected = False
        try:
            coord.submit_voyage_batch(
                "VY-FLT-04",
                [
                    {
                        "voyage_id": "VY-FLT-04",
                        "vessel_id": "TRW-702",
                        "hold_slot": "HOLD-B1",
                        "seq_no": 1,
                        "epoch_sec": 1770001000,
                        "hold_status": "LADEN",
                        "cargo_tons": 15.0,
                        "brine_temp_c": float("nan"),
                        "ambient_sea_c": 25.0,
                        "compressor_duty": 0.4,
                        "defrost_delta_c": 0.0,
                        "target_kw": 50.0,
                    }
                ],
                idempotency_key="flt-nan",
            )
        except IngestValidationError:
            nan_rejected = True

        retract = coord.retract_voyage("VY-FLT-01", reason="fault_replay_retract")
        return {
            "command": "fault-replay",
            "initial_commit_rev": first["receipt"]["lock_rev"],
            "idempotent_replay_dedup": replay["receipt"]["deduplicated"],
            "lock_conflict_caught": lock_conflict_caught,
            "future_leak_caught": future_leak_caught,
            "nan_rejected": nan_rejected,
            "post_retract_step_index": retract["model_state"]["step_index"],
            "all_fault_guards_passed": (
                replay["receipt"]["deduplicated"]
                and lock_conflict_caught
                and future_leak_caught
                and nan_rejected
                and retract["model_state"]["step_index"] == 0
            ),
        }
    finally:
        coord.close()


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="trawler_reefer_align",
        description="Pelagic trawler cold-chain load regression CLI.",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("TRAWLER_REEFER_DB", ":memory:"),
        help="SQLite WAL ledger path (default: :memory: or TRAWLER_REEFER_DB)",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    sub.add_parser("demo", help="Run end-to-end fleet regression demonstration")

    bench_p = sub.add_parser("bench", help="Run four-mode parity and memory benchmark")
    bench_p.add_argument("--items", type=int, default=400, help="Number of telemetry frames")
    bench_p.add_argument("--seed", type=int, default=42, help="Deterministic generator seed")

    sub.add_parser("fault-replay", help="Replay concurrency, leakage, and retraction faults")

    serve_p = sub.add_parser("serve", help="Start HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point."""
    parser = build_parser()
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(raw_argv)
    explicit_db = any(tok == "--db" or tok.startswith("--db=") for tok in raw_argv)

    if args.subcommand == "demo":
        if explicit_db:
            print(json.dumps(run_demo(db_path=args.db), indent=2))
        else:
            with tempfile.TemporaryDirectory() as tmp_dir:
                print(json.dumps(run_demo(db_path=str(Path(tmp_dir) / "demo.sqlite3")), indent=2))
        return 0

    if args.subcommand == "bench":
        report = HoldReconcileBench().run_streaming_bench(
            item_count=args.items, seed=args.seed
        )
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.parity.passed else 1

    if args.subcommand == "fault-replay":
        if explicit_db:
            result = run_fault_replay(db_path=args.db)
        else:
            with tempfile.TemporaryDirectory() as tmp_dir:
                result = run_fault_replay(db_path=str(Path(tmp_dir) / "fault.sqlite3"))
        print(json.dumps(result, indent=2))
        return 0 if result["all_fault_guards_passed"] else 1

    if args.subcommand == "serve":
        coord = FleetRegressionCoordinator(db_path=args.db)
        server = create_http_server(args.host, args.port, coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
