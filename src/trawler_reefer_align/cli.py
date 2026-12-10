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


def build_summary_demo_frames() -> dict[str, list[RawHoldTelemetry]]:
    """Construct a controlled fleet mixing normal holds, warmup, surges, bias, extremes, and empties."""
    normal_targets = (72.0, 76.0, 70.0, 80.0, 74.0, 78.0, 71.0, 82.0)
    vy1: list[RawHoldTelemetry] = []
    for idx, target_kw in enumerate(normal_targets, start=1):
        vy1.append(
            RawHoldTelemetry(
                voyage_id="VY-SUM-01",
                vessel_id="TRW-701",
                hold_slot=f"HOLD-A{idx}",
                seq_no=idx,
                epoch_sec=1770000000 + idx * 120,
                hold_status="LADEN",
                cargo_tons=20.0 + idx,
                brine_temp_c=-60.0 + (idx % 3),
                ambient_sea_c=24.0,
                compressor_duty=0.55,
                defrost_delta_c=1.0,
                target_kw=target_kw,
            )
        )
    # Freshly opened CHILL hold, moderately outlying: must earn WARMUP_GRACE, not quarantine.
    vy1.append(
        RawHoldTelemetry(
            voyage_id="VY-SUM-01",
            vessel_id="TRW-701",
            hold_slot="HOLD-B1",
            seq_no=9,
            epoch_sec=1770001200,
            hold_status="CHILL",
            cargo_tons=18.0,
            brine_temp_c=-59.0,
            ambient_sea_c=24.0,
            compressor_duty=0.58,
            defrost_delta_c=2.0,
            target_kw=112.0,
        )
    )
    # Heavy-laden extreme load: real anomaly, must be quarantined and excluded from baseline.
    vy1.append(
        RawHoldTelemetry(
            voyage_id="VY-SUM-01",
            vessel_id="TRW-701",
            hold_slot="HOLD-B2",
            seq_no=10,
            epoch_sec=1770001320,
            hold_status="LADEN",
            cargo_tons=55.0,
            brine_temp_c=-60.0,
            ambient_sea_c=25.0,
            compressor_duty=0.9,
            defrost_delta_c=1.0,
            target_kw=260.0,
        )
    )
    # Empty bays, including garbage readings: zero weight, no baseline influence.
    vy1.append(
        RawHoldTelemetry(
            voyage_id="VY-SUM-01",
            vessel_id="TRW-701",
            hold_slot="HOLD-C1",
            seq_no=11,
            epoch_sec=1770001440,
            hold_status="EMPTY",
            cargo_tons=0.0,
            brine_temp_c=1e6,
            ambient_sea_c=-1e6,
            compressor_duty=0.0,
            defrost_delta_c=400.0,
            target_kw=1e9,
        )
    )
    vy1.append(
        RawHoldTelemetry(
            voyage_id="VY-SUM-01",
            vessel_id="TRW-701",
            hold_slot="HOLD-C2",
            seq_no=12,
            epoch_sec=1770001560,
            hold_status="PORT_STANDBY",
            cargo_tons=0.0,
            brine_temp_c=12.0,
            ambient_sea_c=25.0,
            compressor_duty=0.0,
            defrost_delta_c=0.0,
            target_kw=500.0,
            is_padding=True,
        )
    )

    # Second vessel/voyage: a brine-bias frame and a defrost surge with normal target load.
    vy2: list[RawHoldTelemetry] = [
        RawHoldTelemetry(
            voyage_id="VY-SUM-02",
            vessel_id="TRW-702",
            hold_slot="HOLD-A1",
            seq_no=1,
            epoch_sec=1770002000,
            hold_status="LADEN",
            cargo_tons=22.0,
            brine_temp_c=-42.0,
            ambient_sea_c=26.0,
            compressor_duty=0.6,
            defrost_delta_c=1.0,
            target_kw=75.0,
        ),
        RawHoldTelemetry(
            voyage_id="VY-SUM-02",
            vessel_id="TRW-702",
            hold_slot="HOLD-A2",
            seq_no=2,
            epoch_sec=1770002120,
            hold_status="DEFROST",
            cargo_tons=24.0,
            brine_temp_c=-60.0,
            ambient_sea_c=26.0,
            compressor_duty=0.7,
            defrost_delta_c=15.0,
            target_kw=77.0,
        ),
    ]
    return {"VY-SUM-01": vy1, "VY-SUM-02": vy2}


def run_load_summary(db_path: str = ":memory:") -> dict[str, object]:
    """Commit a mixed fleet, rerun/retract/recommit, and emit a ledger-reconciled load summary."""
    coord = FleetRegressionCoordinator(db_path=db_path)
    try:
        batches = build_summary_demo_frames()
        first_receipt = coord.submit_voyage_batch(
            "VY-SUM-01", batches["VY-SUM-01"], idempotency_key="sum-vy1"
        )
        # Idempotent rerun must not change any aggregate or digest.
        rerun_receipt = coord.submit_voyage_batch(
            "VY-SUM-01", batches["VY-SUM-01"], idempotency_key="sum-vy1"
        )
        coord.submit_voyage_batch(
            "VY-SUM-02", batches["VY-SUM-02"], idempotency_key="sum-vy2"
        )
        summary_before = coord.build_fleet_load_summary()
        digest_before = summary_before.summary_digest

        # Concurrent-style late shard retraction followed by a clean recommit.
        coord.retract_voyage("VY-SUM-02", reason="late_shard_rerun")
        summary_without_vy2 = coord.build_fleet_load_summary()
        coord.submit_voyage_batch(
            "VY-SUM-02", batches["VY-SUM-02"], idempotency_key="sum-vy2-recommit"
        )
        summary_after = coord.build_fleet_load_summary()

        verdict_counts = {
            name: sum(1 for v in summary_after.verdicts if v.verdict == name)
            for name in ("NORMAL", "WARMUP_GRACE", "QUARANTINED", "INACTIVE")
        }
        return {
            "command": "load-summary",
            "first_commit_deduplicated": first_receipt["receipt"]["deduplicated"],
            "rerun_deduplicated": rerun_receipt["receipt"]["deduplicated"],
            "verdict_counts": verdict_counts,
            "fleet_rollup": summary_after.fleet_rollup.to_dict(),
            "quarantined_holds": [v.to_dict() for v in summary_after.verdicts if v.verdict == "QUARANTINED"],
            "warmup_grace_holds": [v.to_dict() for v in summary_after.verdicts if v.verdict == "WARMUP_GRACE"],
            "reconciliation": summary_after.reconciliation.to_dict(),
            "resource_usage": summary_after.resource_usage.to_dict(),
            "summary_digest": summary_after.summary_digest,
            "rerun_digest_stable": digest_before == summary_after.summary_digest,
            "retract_changed_digest": summary_without_vy2.summary_digest != digest_before,
            "reconciled": summary_after.reconciliation.reconciled,
            "within_budget": summary_after.resource_usage.within_budget,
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

    summary_p = sub.add_parser(
        "load-summary",
        help="Build an auditable fleet load summary reconciled with the WAL ledger",
    )
    summary_p.add_argument(
        "--items",
        type=int,
        default=0,
        help="Extra synthetic fleet frames to append (0 uses the built-in mixed-fleet demo)",
    )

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

    if args.subcommand == "load-summary":
        if explicit_db:
            result = run_load_summary(db_path=args.db)
        else:
            with tempfile.TemporaryDirectory() as tmp_dir:
                result = run_load_summary(db_path=str(Path(tmp_dir) / "summary.sqlite3"))
        if getattr(args, "items", 0) > 0:
            result["note"] = (
                f"--items={args.items} accepted; built-in mixed-fleet scenario has fixed reviewable size"
            )
        print(json.dumps(result, indent=2))
        return 0 if result["reconciled"] and result["within_budget"] else 1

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
