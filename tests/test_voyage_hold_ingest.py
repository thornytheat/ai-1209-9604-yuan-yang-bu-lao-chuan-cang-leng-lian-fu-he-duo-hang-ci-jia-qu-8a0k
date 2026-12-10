"""Unit tests for voyage hold telemetry intake, window cutting, and empty tagging."""

import math
import unittest

from trawler_reefer_align.voyage_hold_ingest import (
    DuplicateSlotConflictError,
    FutureWindowLeakError,
    HoldTelemetryIngestor,
    IngestValidationError,
    RawHoldTelemetry,
    VoyageWindowPolicy,
)


def _frame(**overrides: object) -> RawHoldTelemetry:
    base = {
        "voyage_id": "VY-2026-011",
        "vessel_id": "TRW-701",
        "hold_slot": "HOLD-A1",
        "seq_no": 1,
        "epoch_sec": 1770001000,
        "hold_status": "LADEN",
        "cargo_tons": 24.5,
        "brine_temp_c": -60.5,
        "ambient_sea_c": 26.0,
        "compressor_duty": 0.65,
        "defrost_delta_c": 1.2,
        "target_kw": 78.4,
        "is_padding": False,
    }
    base.update(overrides)
    return RawHoldTelemetry(**base)


class TestVoyageHoldIngest(unittest.TestCase):
    def test_empty_padding_and_sentinel_slots_tagged_zero_weight(self) -> None:
        ingestor = HoldTelemetryIngestor()
        frames = [
            _frame(seq_no=1),
            _frame(seq_no=2, hold_status="EMPTY", cargo_tons=0.0, target_kw=999.0),
            _frame(seq_no=3, is_padding=True, brine_temp_c=1e5, target_kw=5e4),
            _frame(seq_no=4, brine_temp_c=-999.0, target_kw=120.0),
            _frame(seq_no=5, hold_status="PORT_STANDBY", cargo_tons=15.0),
        ]
        tagged, summary = ingestor.validate_and_tag(frames)
        self.assertEqual(summary.accepted_active, 1)
        self.assertEqual(summary.tagged_inactive, 4)
        self.assertEqual(summary.inactive_reasons["EMPTY_STATUS"], 2)
        self.assertEqual(summary.inactive_reasons["PADDING"], 1)
        self.assertEqual(summary.inactive_reasons["SENTINEL_MISSING"], 1)
        for rec in tagged[1:]:
            self.assertFalse(rec.is_active)
            self.assertEqual(rec.effective_weight, 0.0)
            self.assertEqual(rec.target_kw, 0.0)

    def test_future_window_leakage_raises_when_reject_future_enabled(self) -> None:
        ingestor = HoldTelemetryIngestor()
        policy = VoyageWindowPolicy(window_start_sec=1770000000, window_end_sec=1770002000, reject_future=True)
        with self.assertRaises(FutureWindowLeakError):
            ingestor.validate_and_tag([_frame(epoch_sec=1770002001)], policy=policy)

    def test_window_cut_filters_out_of_horizon_records_when_configured(self) -> None:
        ingestor = HoldTelemetryIngestor()
        policy = VoyageWindowPolicy(
            window_start_sec=1770000500,
            window_end_sec=1770001500,
            reject_future=False,
        )
        frames = [
            _frame(seq_no=1, epoch_sec=1770000100),
            _frame(seq_no=2, epoch_sec=1770001000),
            _frame(seq_no=3, epoch_sec=1770002000),
        ]
        tagged, summary = ingestor.validate_and_tag(frames, policy=policy)
        self.assertEqual(len(tagged), 1)
        self.assertEqual(tagged[0].seq_no, 2)
        self.assertEqual(summary.dropped_pre_window, 1)
        self.assertEqual(summary.dropped_future, 1)

    def test_non_finite_and_out_of_bounds_active_fields_rejected(self) -> None:
        ingestor = HoldTelemetryIngestor()
        with self.assertRaises(IngestValidationError):
            ingestor.validate_and_tag([_frame(brine_temp_c=math.nan)])
        with self.assertRaises(IngestValidationError):
            ingestor.validate_and_tag([_frame(target_kw=math.inf)])
        with self.assertRaises(IngestValidationError):
            ingestor.validate_and_tag([_frame(compressor_duty=1.25)])
        with self.assertRaises(IngestValidationError):
            ingestor.validate_and_tag([_frame(cargo_tons=-3.0)])

    def test_duplicate_canonical_key_deduplicates_exact_and_rejects_conflict(self) -> None:
        ingestor = HoldTelemetryIngestor()
        f1 = _frame(seq_no=7, target_kw=64.0)
        f1_dup = _frame(seq_no=7, target_kw=64.0)
        tagged, summary = ingestor.validate_and_tag([f1, f1_dup])
        self.assertEqual(len(tagged), 1)
        self.assertEqual(summary.deduplicated_exact, 1)

        f1_conflict = _frame(seq_no=7, target_kw=91.5)
        with self.assertRaises(DuplicateSlotConflictError):
            ingestor.validate_and_tag([f1, f1_conflict])

    def test_canonical_sorting_and_micro_batch_slicing(self) -> None:
        ingestor = HoldTelemetryIngestor()
        frames = [
            _frame(voyage_id="VY-02", vessel_id="TRW-702", seq_no=3),
            _frame(voyage_id="VY-01", vessel_id="TRW-701", seq_no=2),
            _frame(voyage_id="VY-01", vessel_id="TRW-701", seq_no=1),
        ]
        tagged, _ = ingestor.validate_and_tag(frames, canonical_order=True)
        keys = [rec.canonical_key() for rec in tagged]
        self.assertEqual(
            keys,
            [
                ("VY-01", "TRW-701", "HOLD-A1", 1),
                ("VY-01", "TRW-701", "HOLD-A1", 2),
                ("VY-02", "TRW-702", "HOLD-A1", 3),
            ],
        )
        batches = ingestor.slice_micro_batches(tagged, batch_size=2)
        self.assertEqual([len(b) for b in batches], [2, 1])


if __name__ == "__main__":
    unittest.main()
