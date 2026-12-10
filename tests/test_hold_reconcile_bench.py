"""Unit tests for multi-mode numerical parity and streaming memory benchmark."""

import unittest

from trawler_reefer_align.empty_bay_mask import CalibrationProfile
from trawler_reefer_align.hold_reconcile_bench import HoldReconcileBench
from trawler_reefer_align.voyage_hold_ingest import RawHoldTelemetry


class TestHoldReconcileBench(unittest.TestCase):
    def test_four_mode_parity_passes_on_mixed_active_and_empty_fleet_frames(self) -> None:
        bench = HoldReconcileBench()
        frames = bench.generate_fleet_frames(item_count=60, seed=42)
        report = bench.verify_four_mode_parity(frames, calibration=CalibrationProfile())
        self.assertTrue(report.passed)
        self.assertTrue(report.digests_match)
        self.assertLessEqual(report.max_weight_diff, 1e-12)
        self.assertLessEqual(report.max_grad_diff, 1e-12)
        self.assertLessEqual(report.max_loss_diff, 1e-12)
        self.assertLessEqual(report.empty_mask_diff, 1e-12)

    def test_parity_with_varying_micro_batch_sizes_stays_identical(self) -> None:
        bench = HoldReconcileBench()
        frames = bench.generate_fleet_frames(item_count=45, seed=17)
        cal = CalibrationProfile("cal-v2", brine_offset_c=-58.0, compressor_gain=1.15, ambient_coeff=0.4)
        rep_b3 = bench.verify_four_mode_parity(frames, calibration=cal, micro_batch_size=3)
        rep_b11 = bench.verify_four_mode_parity(frames, calibration=cal, micro_batch_size=11)
        self.assertTrue(rep_b3.passed)
        self.assertTrue(rep_b11.passed)
        self.assertEqual(rep_b3.final_weights, rep_b11.final_weights)
        self.assertEqual(rep_b3.final_bias, rep_b11.final_bias)

    def test_parity_holds_when_constant_hold_features_present(self) -> None:
        bench = HoldReconcileBench()
        frames = [
            RawHoldTelemetry("VY-C", "TRW-1", "H1", i, 1000 + i * 60, "LADEN", 20.0, -60.0, 22.0, 0.5, 0.0, 60.0 + i)
            for i in range(1, 9)
        ]
        report = bench.verify_four_mode_parity(frames)
        self.assertTrue(report.passed)
        self.assertEqual(report.empty_mask_diff, 0.0)

    def test_streaming_bench_reports_throughput_and_peak_memory(self) -> None:
        bench = HoldReconcileBench()
        run = bench.run_streaming_bench(item_count=120, seed=9)
        self.assertTrue(run.parity.passed)
        self.assertEqual(run.item_count, 120)
        self.assertGreater(run.active_count, 0)
        self.assertGreater(run.masked_count, 0)
        self.assertGreater(run.items_per_sec, 0.0)
        self.assertGreater(run.peak_memory_kib, 0.0)

    def test_generator_rejects_non_positive_item_count(self) -> None:
        with self.assertRaises(ValueError):
            HoldReconcileBench.generate_fleet_frames(item_count=0)
        with self.assertRaises(ValueError):
            HoldReconcileBench.generate_fleet_frames(item_count=-5)

    def test_bench_report_serialization_contains_expected_keys(self) -> None:
        bench = HoldReconcileBench()
        payload = bench.run_streaming_bench(item_count=40, seed=1).to_dict()
        self.assertIn("elapsed_ms", payload)
        self.assertIn("peak_memory_kib", payload)
        self.assertIn("parity", payload)
        self.assertTrue(payload["parity"]["passed"])


if __name__ == "__main__":
    unittest.main()
