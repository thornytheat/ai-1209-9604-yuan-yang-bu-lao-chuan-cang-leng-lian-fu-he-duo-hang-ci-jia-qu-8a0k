"""Unit tests for SQLite WAL calibration ledger, locking, retraction, and rollback."""

import tempfile
import unittest
from pathlib import Path

from trawler_reefer_align.compressor_decay_step import CompressorModelState
from trawler_reefer_align.coordinator import FleetRegressionCoordinator
from trawler_reefer_align.fleet_wal_store import (
    FleetWalLedger,
    OptimisticLockConflictError,
    UnknownVersionError,
    VoyageNotFoundError,
)
from trawler_reefer_align.hold_reconcile_bench import HoldReconcileBench


class TestFleetWalStore(unittest.TestCase):
    def test_file_backed_sqlite_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "fleet.sqlite3")
            ledger = FleetWalLedger(db_path=db_path)
            try:
                self.assertEqual(ledger.journal_mode(), "wal")
                ver = ledger.get_active_version()
                self.assertEqual(ver.version_id, "cal-v1")
                self.assertEqual(ver.lock_rev, 1)
            finally:
                ledger.close()

    def test_optimistic_lock_conflict_and_idempotency_deduplication(self) -> None:
        ledger = FleetWalLedger(":memory:")
        try:
            state = CompressorModelState("cal-v1", 1, (0.1, 0.2, 0.3, 0.4), 5.0)
            r1 = ledger.commit_voyage(
                idempotency_key="idem-001",
                voyage_id="VY-1",
                rule_version="cal-v1",
                expected_lock_rev=1,
                shard_digest="digest-1",
                active_count=4,
                masked_count=1,
                total_weight=80.0,
                records_payload=[{"voyage_id": "VY-1"}],
                model_state=state,
            )
            self.assertFalse(r1.deduplicated)
            self.assertEqual(r1.lock_rev, 2)

            # Retry with same idempotency_key deduplicates cleanly even without incrementing lock_rev.
            r1_dup = ledger.commit_voyage(
                idempotency_key="idem-001",
                voyage_id="VY-1",
                rule_version="cal-v1",
                expected_lock_rev=1,
                shard_digest="digest-1",
                active_count=4,
                masked_count=1,
                total_weight=80.0,
                records_payload=[{"voyage_id": "VY-1"}],
                model_state=state,
            )
            self.assertTrue(r1_dup.deduplicated)
            self.assertEqual(r1_dup.commit_id, r1.commit_id)

            # Stale lock_rev on a new idempotency key raises OptimisticLockConflictError.
            with self.assertRaises(OptimisticLockConflictError):
                ledger.commit_voyage(
                    idempotency_key="idem-002",
                    voyage_id="VY-2",
                    rule_version="cal-v1",
                    expected_lock_rev=1,
                    shard_digest="digest-2",
                    active_count=4,
                    masked_count=0,
                    total_weight=90.0,
                    records_payload=[{"voyage_id": "VY-2"}],
                    model_state=state,
                )
        finally:
            ledger.close()

    def test_retract_voyage_recomputes_exact_clean_state_without_residual(self) -> None:
        frames = HoldReconcileBench.generate_fleet_frames(item_count=20, seed=5)
        vy_a = frames[:10]
        vy_b = frames[10:]

        # Baseline coordinator with only VY-A
        coord_clean = FleetRegressionCoordinator(":memory:")
        coord_retract = FleetRegressionCoordinator(":memory:")
        try:
            coord_clean.submit_voyage_batch("VY-A", vy_a, idempotency_key="k-a")
            coord_retract.submit_voyage_batch("VY-A", vy_a, idempotency_key="k-a")
            coord_retract.submit_voyage_batch("VY-B", vy_b, idempotency_key="k-b")
            coord_retract.retract_voyage("VY-B", reason="late_corrupt_shard")

            self.assertEqual(coord_retract.model_state.step_index, coord_clean.model_state.step_index)
            self.assertEqual(coord_retract.model_state.weights, coord_clean.model_state.weights)
            self.assertEqual(coord_retract.model_state.bias, coord_clean.model_state.bias)
            self.assertNotIn(
                "VY-B",
                coord_retract.fence.snapshot().voyage_surge_counts,
            )
        finally:
            coord_clean.close()
            coord_retract.close()

    def test_version_rollback_isolates_v2_commits_and_restores_v1_weights(self) -> None:
        frames = HoldReconcileBench.generate_fleet_frames(item_count=16, seed=19)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "rollback.sqlite3")
            coord = FleetRegressionCoordinator(db_path=db_path)
            try:
                coord.submit_voyage_batch("VY-V1", frames[:8], idempotency_key="v1-k1")
                v1_weights = coord.model_state.weights
                v1_bias = coord.model_state.bias

                coord.publish_calibration_version("cal-v2", -55.0, 1.2, 0.4)
                coord.submit_voyage_batch("VY-V2", frames[8:], idempotency_key="v2-k1")
                self.assertEqual(coord.model_state.rule_version, "cal-v2")

                rb = coord.rollback_to_version("cal-v1", reason="sensor_bias_revert")
                self.assertEqual(rb["target_version"]["version_id"], "cal-v1")
                self.assertEqual(rb["invalidated_versions"], ["cal-v2"])
                self.assertEqual(rb["rolled_back_voyages"], ["VY-V2"])
                self.assertEqual(coord.model_state.rule_version, "cal-v1")
                self.assertEqual(coord.model_state.weights, v1_weights)
                self.assertEqual(coord.model_state.bias, v1_bias)
                self.assertEqual(coord.fence.active_version, "cal-v1")
                self.assertEqual(coord.fence.snapshot().tracked_versions, ("cal-v1",))
            finally:
                coord.close()

            # Re-open from WAL file and confirm state survived restart cleanly.
            coord2 = FleetRegressionCoordinator(db_path=db_path)
            try:
                self.assertEqual(coord2.model_state.rule_version, "cal-v1")
                self.assertEqual(coord2.model_state.weights, v1_weights)
                self.assertEqual(coord2.model_state.bias, v1_bias)
            finally:
                coord2.close()

    def test_retract_missing_voyage_and_rollback_unknown_version_raise(self) -> None:
        ledger = FleetWalLedger(":memory:")
        try:
            with self.assertRaises(VoyageNotFoundError):
                ledger.retract_voyage("VY-MISSING", expected_lock_rev=1)
            with self.assertRaises(UnknownVersionError):
                ledger.rollback_to_version("cal-v999", expected_lock_rev=1)
        finally:
            ledger.close()

    def test_audit_events_record_publish_commit_retract_and_rollback(self) -> None:
        frames = HoldReconcileBench.generate_fleet_frames(item_count=8, seed=3)
        coord = FleetRegressionCoordinator(":memory:")
        try:
            coord.submit_voyage_batch("VY-1", frames, idempotency_key="ev-1")
            coord.retract_voyage("VY-1")
            coord.publish_calibration_version("cal-v2", -58.0, 1.1, 0.35)
            coord.rollback_to_version("cal-v1")
            event_types = [e["event_type"] for e in coord.ledger.list_audit_events()]
            self.assertEqual(
                event_types,
                [
                    "VERSION_PUBLISH",
                    "VOYAGE_COMMIT",
                    "VOYAGE_RETRACT",
                    "VERSION_PUBLISH",
                    "VERSION_ROLLBACK",
                ],
            )
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
