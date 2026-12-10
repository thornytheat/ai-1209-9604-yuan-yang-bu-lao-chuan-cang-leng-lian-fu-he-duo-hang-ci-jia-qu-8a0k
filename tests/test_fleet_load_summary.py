"""Unit tests for auditable fleet load summaries, robust boundaries, and ledger reconciliation."""

from __future__ import annotations

import json
import unittest

from trawler_reefer_align.coordinator import FleetRegressionCoordinator
from trawler_reefer_align.empty_bay_mask import CalibrationProfile
from trawler_reefer_align.fleet_load_summary import (
    ResourceBudgetExceededError,
    SummaryBoundaryConfig,
    VERDICT_INACTIVE,
    VERDICT_NORMAL,
    VERDICT_QUARANTINED,
    VERDICT_WARMUP_GRACE,
    FleetLoadSummarizer,
)
from trawler_reefer_align.hold_reconcile_bench import HoldReconcileBench
from trawler_reefer_align.http_api import ReeferHttpRouter
from trawler_reefer_align.voyage_hold_ingest import (
    HoldTelemetryIngestor,
    RawHoldTelemetry,
)


def _normal_frame(voyage_id: str, vessel: str, slot: str, seq: int, target_kw: float, **kw: object) -> RawHoldTelemetry:
    base = {
        "voyage_id": voyage_id,
        "vessel_id": vessel,
        "hold_slot": slot,
        "seq_no": seq,
        "epoch_sec": 1770000000 + seq * 120,
        "hold_status": "LADEN",
        "cargo_tons": 20.0 + (seq % 4),
        "brine_temp_c": -60.0 + (seq % 3),
        "ambient_sea_c": 24.0,
        "compressor_duty": 0.55,
        "defrost_delta_c": 1.0,
        "target_kw": target_kw,
        "is_padding": False,
    }
    base.update(kw)
    return RawHoldTelemetry(**base)


def _stable_voyage(voyage_id: str = "VY-T-01", vessel: str = "TRW-701") -> list[RawHoldTelemetry]:
    targets = (72.0, 76.0, 70.0, 80.0, 74.0, 78.0, 71.0, 82.0)
    return [
        _normal_frame(voyage_id, vessel, f"HOLD-A{i}", i, t)
        for i, t in enumerate(targets, start=1)
    ]


class TestFleetLoadSummary(unittest.TestCase):
    def setUp(self) -> None:
        self.summarizer = FleetLoadSummarizer()
        self.ingestor = HoldTelemetryIngestor()
        self.cal = CalibrationProfile()

    def _verdict_map(self, frames):
        tagged, _ = self.ingestor.validate_and_tag(frames)
        boundaries = self.summarizer.derive_boundaries(tagged)
        verdicts = self.summarizer.classify_records(tagged, boundaries)
        return {v.canonical_key: v for v in verdicts}, boundaries

    def test_empty_bays_carry_zero_weight_and_never_enter_baseline(self) -> None:
        frames = _stable_voyage() + [
            RawHoldTelemetry("VY-T-01", "TRW-701", "HOLD-E1", 9, 1770001200, "EMPTY",
                             0.0, 1e6, -1e6, 0.0, 400.0, 1e9),
            RawHoldTelemetry("VY-T-01", "TRW-701", "HOLD-E2", 10, 1770001320, "PORT_STANDBY",
                             0.0, 12.0, 25.0, 0.0, 0.0, 500.0, is_padding=True),
        ]
        summary = self.summarizer.build_from_frames(frames, self.cal)
        rollup = summary.fleet_rollup
        self.assertEqual(rollup.active_count, 8)
        self.assertEqual(rollup.inactive_count, 2)
        self.assertEqual(rollup.gross_cargo_tons, rollup.baseline_cargo_tons)
        self.assertEqual(rollup.quarantined_count, 0)
        inactive = [v for v in summary.verdicts if v.verdict == VERDICT_INACTIVE]
        self.assertEqual(len(inactive), 2)
        for verdict in inactive:
            self.assertEqual(verdict.weight, 0.0)
            self.assertEqual(verdict.attenuation_factor, 0.0)

        # Appending arbitrary garbage empty bays leaves every baseline statistic bit-identical.
        padded = frames + [
            RawHoldTelemetry("VY-T-99", "TRW-PAD", "HOLD-P", 900, 1770009000, "EMPTY",
                             0.0, 1e9, -1e9, 0.0, 900.0, 1e12),
        ]
        summary_padded = self.summarizer.build_from_frames(padded, self.cal)
        self.assertEqual(
            summary_padded.fleet_rollup.baseline_mean_target_kw,
            rollup.baseline_mean_target_kw,
        )
        self.assertEqual(summary_padded.summary_digest, summary.summary_digest)

    def test_extreme_heavy_load_is_quarantined_and_excluded_from_baseline(self) -> None:
        frames = _stable_voyage() + [
            _normal_frame("VY-T-01", "TRW-701", "HOLD-X1", 9, 260.0, cargo_tons=55.0, compressor_duty=0.9),
        ]
        verdict_map, _ = self._verdict_map(frames)
        extreme = verdict_map[("VY-T-01", "TRW-701", "HOLD-X1", 9)]
        self.assertEqual(extreme.verdict, VERDICT_QUARANTINED)
        self.assertIn("TARGET_KW", extreme.breach_reasons)

        summary = self.summarizer.build_from_frames(frames, self.cal)
        normal_only = self.summarizer.build_from_frames(_stable_voyage(), self.cal)
        self.assertEqual(
            summary.fleet_rollup.baseline_mean_target_kw,
            normal_only.fleet_rollup.baseline_mean_target_kw,
        )
        self.assertEqual(summary.fleet_rollup.baseline_sample_count, 8)
        self.assertEqual(summary.fleet_rollup.quarantined_cargo_tons, 55.0)
        self.assertGreater(summary.fleet_rollup.gross_cargo_tons, summary.fleet_rollup.baseline_cargo_tons)

    def test_fresh_chill_hold_gets_warmup_grace_but_same_breach_in_laden_is_quarantined(self) -> None:
        frames = _stable_voyage()
        warmup = _normal_frame("VY-T-01", "TRW-701", "HOLD-W1", 9, 112.0, hold_status="CHILL")
        laden_breach = _normal_frame("VY-T-01", "TRW-701", "HOLD-W2", 10, 112.0, hold_status="LADEN")
        verdict_map, _ = self._verdict_map(frames + [warmup, laden_breach])

        grace = verdict_map[("VY-T-01", "TRW-701", "HOLD-W1", 9)]
        quarantined = verdict_map[("VY-T-01", "TRW-701", "HOLD-W2", 10)]
        self.assertEqual(grace.verdict, VERDICT_WARMUP_GRACE)
        self.assertTrue(grace.warmup_eligible)
        self.assertEqual(grace.warmup_rank, 1)
        self.assertGreater(abs(grace.robust_z["TARGET_KW"]), 3.5)
        self.assertEqual(quarantined.verdict, VERDICT_QUARANTINED)
        self.assertFalse(quarantined.warmup_eligible)

        # A breach past the grace boundary is quarantined even for a warmup hold.
        beyond = _normal_frame("VY-T-01", "TRW-701", "HOLD-W3", 11, 260.0, hold_status="CHILL")
        verdict_map2, _ = self._verdict_map(frames + [warmup, beyond])
        self.assertEqual(
            verdict_map2[("VY-T-01", "TRW-701", "HOLD-W3", 11)].verdict,
            VERDICT_QUARANTINED,
        )

        # After the warmup window (rank > configured max), a CHILL hold loses grace.
        later = [
            _normal_frame("VY-T-02", "TRW-702", f"HOLD-L{i}", i, 70.0 + i, hold_status="CHILL")
            for i in range(1, 7)
        ]
        later.append(
            _normal_frame("VY-T-02", "TRW-702", "HOLD-L7", 7, 250.0, hold_status="CHILL")
        )
        verdict_map3, _ = self._verdict_map(later)
        self.assertEqual(
            verdict_map3[("VY-T-02", "TRW-702", "HOLD-L7", 7)].verdict,
            VERDICT_QUARANTINED,
        )

    def test_thin_voyage_brine_bias_is_not_false_flagged_but_defrost_gate_still_holds(self) -> None:
        frames = [
            _normal_frame("VY-T-THIN", "TRW-702", "HOLD-A1", 1, 75.0, brine_temp_c=-42.0),
            _normal_frame("VY-T-THIN", "TRW-702", "HOLD-A2", 2, 77.0,
                          hold_status="DEFROST", defrost_delta_c=15.0),
        ]
        verdict_map, boundaries = self._verdict_map(frames)
        self.assertEqual(
            boundaries["VY-T-THIN"]["TARGET_KW"].source,
            "VOYAGE_INSUFFICIENT",
        )
        self.assertEqual(
            boundaries["FLEET"]["TARGET_KW"].source,
            "FLEET",
        )
        bias = verdict_map[("VY-T-THIN", "TRW-702", "HOLD-A1", 1)]
        surge = verdict_map[("VY-T-THIN", "TRW-702", "HOLD-A2", 2)]
        self.assertEqual(bias.verdict, VERDICT_NORMAL)
        self.assertEqual(surge.verdict, VERDICT_QUARANTINED)
        self.assertEqual(surge.breach_reasons, ("DEFROST_SURGE",))

    def test_summary_is_deterministic_and_order_independent(self) -> None:
        frames = _stable_voyage() + [
            _normal_frame("VY-T-01", "TRW-701", "HOLD-X1", 9, 260.0, cargo_tons=55.0),
        ]
        s1 = self.summarizer.build_from_frames(frames, self.cal)
        s2 = self.summarizer.build_from_frames(list(reversed(frames)), self.cal)
        self.assertEqual(s1.summary_digest, s2.summary_digest)
        self.assertEqual(
            [v.verdict for v in s1.verdicts],
            [v.verdict for v in s2.verdicts],
        )
        self.assertEqual(
            s1.fleet_rollup.baseline_mean_target_kw,
            s2.fleet_rollup.baseline_mean_target_kw,
        )

    def test_zero_spread_channel_cannot_false_flag_constant_holds(self) -> None:
        frames = [
            _normal_frame("VY-C", "TRW-701", "H1", i, 60.0, brine_temp_c=-60.0, cargo_tons=20.0)
            for i in range(1, 7)
        ]
        verdict_map, _ = self._verdict_map(frames)
        self.assertTrue(all(v.verdict == VERDICT_NORMAL for v in verdict_map.values()))

    def test_boundary_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            SummaryBoundaryConfig(strict_z=9.0, grace_z=3.0)
        with self.assertRaises(ValueError):
            SummaryBoundaryConfig(warmup_max_active_rank=0)
        with self.assertRaises(ValueError):
            SummaryBoundaryConfig(time_budget_ms=0.0)
        loaded = SummaryBoundaryConfig.from_mapping(
            {"strict_z": 4.0, "warmup_statuses": ["CHILL", "LADEN"]}
        )
        self.assertEqual(loaded.strict_z, 4.0)
        self.assertEqual(loaded.warmup_statuses, ("CHILL", "LADEN"))

    def test_resource_budget_breach_raises_and_measure_reports_usage(self) -> None:
        tight = SummaryBoundaryConfig(time_budget_ms=400.0, memory_budget_kib=1.0)
        guard = FleetLoadSummarizer(config=tight)
        with self.assertRaises(ResourceBudgetExceededError):
            guard.build_from_frames(_stable_voyage(), self.cal)

        result, usage = self.summarizer.measure(
            lambda: self.summarizer.build_from_frames(_stable_voyage(), self.cal)
        )
        self.assertTrue(usage.within_budget)
        self.assertGreater(usage.elapsed_ms, 0.0)
        self.assertGreater(usage.peak_memory_kib, 0.0)
        self.assertEqual(result.rule_version, "cal-v1")


class TestSummaryLedgerReconciliation(unittest.TestCase):
    def test_summary_reconciles_after_rerun_retract_rollback_and_is_order_stable(self) -> None:
        frames = HoldReconcileBench.generate_fleet_frames(item_count=48, seed=101)
        coord = FleetRegressionCoordinator(":memory:")
        try:
            coord.submit_voyage_batch("VY-R-01", frames[:24], idempotency_key="r1")
            coord.submit_voyage_batch("VY-R-02", frames[24:], idempotency_key="r2")
            # Idempotent rerun changes nothing.
            coord.submit_voyage_batch("VY-R-02", frames[24:], idempotency_key="r2")
            s1 = coord.build_fleet_load_summary()
            s1_again = coord.build_fleet_load_summary()
            self.assertTrue(s1.reconciliation.reconciled)
            self.assertEqual(s1.summary_digest, s1_again.summary_digest)
            self.assertLessEqual(
                s1.reconciliation.weight_rel_diff,
                1e-12,
            )
            self.assertLessEqual(s1.reconciliation.weight_abs_diff, 1e-9)

            # Retraction removes the voyage and keeps the summary reconciled.
            coord.retract_voyage("VY-R-02", reason="late_shard")
            s2 = coord.build_fleet_load_summary()
            self.assertTrue(s2.reconciliation.reconciled)
            self.assertNotEqual(s2.summary_digest, s1.summary_digest)
            self.assertEqual(s2.reconciliation.ledger_voyage_ids, ("VY-R-01",))

            # Rollback isolates v2 commits and restores a v1-scoped reconciled summary.
            coord.publish_calibration_version("cal-v2", -58.0, 1.12, 0.38)
            coord.submit_voyage_batch("VY-R-03", frames[24:], idempotency_key="r3")
            rb = coord.rollback_to_version("cal-v1")
            self.assertEqual(rb["target_version"]["version_id"], "cal-v1")
            s3 = coord.build_fleet_load_summary()
            self.assertTrue(s3.reconciliation.reconciled)
            self.assertEqual(s3.rule_version, "cal-v1")
            self.assertEqual(s3.reconciliation.ledger_voyage_ids, ("VY-R-01",))

            payload = s1.to_dict()
            json.dumps(payload)  # full audit payload is JSON-serializable
            self.assertIn("summary_digest", payload)
            self.assertIn("quarantined_holds", payload)
            self.assertIn("warmup_grace_holds", payload)
        finally:
            coord.close()

    def test_http_route_exposes_reconciled_summary_and_budget_breach_status(self) -> None:
        coord = FleetRegressionCoordinator(":memory:")
        router = ReeferHttpRouter(coord)
        frames = HoldReconcileBench.generate_fleet_frames(item_count=24, seed=11)
        try:
            coord.submit_voyage_batch("VY-H-1", frames, idempotency_key="h1")
            code, payload = router.handle_request("GET", "/api/fleet/load-summary")
            self.assertEqual(code, 200)
            self.assertTrue(payload["reconciliation"]["reconciled"])
            self.assertTrue(payload["resource_usage"]["within_budget"])
            self.assertEqual(payload["rule_version"], "cal-v1")

            routes_code, routes = router.handle_request("GET", "/routes")
            self.assertEqual(routes_code, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/fleet/load-summary", paths)
        finally:
            coord.close()

    def test_reconciliation_detects_tampered_ledger_rows(self) -> None:
        frames = HoldReconcileBench.generate_fleet_frames(item_count=16, seed=23)
        coord = FleetRegressionCoordinator(":memory:")
        try:
            coord.submit_voyage_batch("VY-TAMPER", frames, idempotency_key="t1")
            ledger = coord.ledger
            active = ledger.list_active_commits()[0]
            ledger._conn.execute(
                "UPDATE voyage_commits SET active_count = active_count + 7 WHERE commit_id = ?",
                (active.commit_id,),
            )
            summary = coord.build_fleet_load_summary()
            self.assertFalse(summary.reconciliation.reconciled)
            self.assertTrue(
                any("active_count mismatch" in m for m in summary.reconciliation.mismatches)
            )

            ledger._conn.execute(
                "UPDATE voyage_commits SET shard_digest = ? WHERE commit_id = ?",
                ("deadbeefcafef00d", active.commit_id),
            )
            summary2 = coord.build_fleet_load_summary()
            self.assertFalse(summary2.reconciliation.per_commit_digest_match)
            self.assertTrue(
                any("shard digest mismatch" in m for m in summary2.reconciliation.mismatches)
            )
        finally:
            coord.close()

    def test_voyage_and_vessel_rollups_partition_fleet_totals(self) -> None:
        frames = _stable_voyage("VY-P-01", "TRW-701") + [
            _normal_frame("VY-P-02", "TRW-702", "HOLD-B1", 1, 74.0),
            _normal_frame("VY-P-02", "TRW-702", "HOLD-B2", 2, 76.0),
        ]
        coord = FleetRegressionCoordinator(":memory:")
        try:
            coord.submit_voyage_batch("VY-P-01", frames[:8], idempotency_key="p1")
            coord.submit_voyage_batch("VY-P-02", frames[8:], idempotency_key="p2")
            summary = coord.build_fleet_load_summary()
            self.assertTrue(summary.reconciliation.reconciled)
            voyage_weight = sum(
                r.gross_cargo_tons for r in summary.voyage_rollups.values()
            )
            vessel_weight = sum(
                r.gross_cargo_tons for r in summary.vessel_rollups.values()
            )
            self.assertAlmostEqual(
                voyage_weight, summary.fleet_rollup.gross_cargo_tons, places=9
            )
            self.assertAlmostEqual(
                vessel_weight, summary.fleet_rollup.gross_cargo_tons, places=9
            )
            self.assertEqual(
                sum(r.active_count for r in summary.voyage_rollups.values()),
                summary.fleet_rollup.active_count,
            )
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
