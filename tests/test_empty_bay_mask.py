"""Unit tests for empty-bay zero-contribution masking and numerical variance safety."""

import math
import unittest

from trawler_reefer_align.empty_bay_mask import (
    CalibrationProfile,
    EmptyBayMasker,
    scaled_l2_norm,
)
from trawler_reefer_align.voyage_hold_ingest import HoldTelemetryIngestor, RawHoldTelemetry


def _tagged_list(frames: list[RawHoldTelemetry]):
    records, _ = HoldTelemetryIngestor().validate_and_tag(frames)
    return records


class TestEmptyBayMask(unittest.TestCase):
    def test_empty_and_padded_bays_yield_exact_zero_contribution_to_moments(self) -> None:
        base_frames = [
            RawHoldTelemetry("VY-1", "TRW-1", "H1", 1, 100, "LADEN", 20.0, -61.0, 22.0, 0.5, 0.5, 60.0),
            RawHoldTelemetry("VY-1", "TRW-1", "H2", 2, 110, "LADEN", 35.0, -58.0, 26.0, 0.7, 1.0, 82.0),
        ]
        padded_frames = base_frames + [
            RawHoldTelemetry("VY-1", "TRW-2", "H3", 3, 120, "EMPTY", 0.0, 1e5, -1e5, 0.0, 0.0, 1e6),
            RawHoldTelemetry("VY-1", "TRW-2", "H4", 4, 130, "LADEN", 40.0, -999.0, 20.0, 0.5, 0.0, 999.0),
            RawHoldTelemetry("VY-1", "TRW-2", "H5", 5, 140, "LADEN", 30.0, -50.0, 30.0, 0.9, 0.0, 500.0, is_padding=True),
        ]
        masker = EmptyBayMasker()
        cal = CalibrationProfile()
        _, stats_clean = masker.mask_and_stabilize(_tagged_list(base_frames), cal)
        stab_padded, stats_padded = masker.mask_and_stabilize(_tagged_list(padded_frames), cal)

        self.assertEqual(stats_clean.active_count, stats_padded.active_count)
        self.assertEqual(stats_clean.total_weight, stats_padded.total_weight)
        self.assertEqual(stats_clean.means, stats_padded.means)
        self.assertEqual(stats_clean.variances, stats_padded.variances)
        for sample in stab_padded:
            if not sample.is_active:
                self.assertEqual(sample.mask_value, 0.0)
                self.assertEqual(sample.weight, 0.0)
                self.assertEqual(sample.features, (0.0, 0.0, 0.0, 0.0))
                self.assertEqual(sample.target_kw, 0.0)

    def test_large_offset_cancellation_protection_preserves_tiny_variance(self) -> None:
        # Features shifted by ~1e6 via large offset preserve 1e-4 deltas without cancellation.
        from trawler_reefer_align.empty_bay_mask import MaskedHoldSample

        s1 = MaskedHoldSample(
            ("VY-2", "TRW-1", "H1", 1), "VY-2", "TRW-1", "H1", 1, 100, "cal-offset",
            True, 1.0, 25.0, (1e6 - 1e-4, 0.0, 0.5, 0.6), 50.0, 0.0,
        )
        s2 = MaskedHoldSample(
            ("VY-2", "TRW-1", "H2", 2), "VY-2", "TRW-1", "H2", 2, 110, "cal-offset",
            True, 1.0, 25.0, (1e6 + 1e-4, 0.0, 0.5002, 0.6), 50.2, 0.0,
        )
        stats = EmptyBayMasker().compute_weighted_stats([s1, s2], "cal-offset")
        self.assertFalse(stats.zero_variance_flags[0])
        self.assertAlmostEqual(stats.variances[0], 1e-8, places=12)

    def test_constant_hold_zero_variance_guard_avoids_nan_or_inf(self) -> None:
        frames = [
            RawHoldTelemetry("VY-3", "TRW-1", "H1", 1, 100, "LADEN", 25.0, -60.0, 24.0, 0.5, 0.0, 55.0),
            RawHoldTelemetry("VY-3", "TRW-1", "H2", 2, 110, "LADEN", 25.0, -60.0, 24.0, 0.5, 0.0, 55.0),
        ]
        masker = EmptyBayMasker()
        stabilized, stats = masker.mask_and_stabilize(_tagged_list(frames), CalibrationProfile())
        self.assertEqual(stats.zero_variance_flags, (True, True, True, True))
        self.assertEqual(stats.scales, (1.0, 1.0, 1.0, 1.0))
        for sample in stabilized:
            self.assertEqual(sample.features, (0.0, 0.0, 0.0, 0.0))
            self.assertTrue(all(math.isfinite(x) for x in sample.features))

    def test_all_masked_batch_returns_safe_empty_stats(self) -> None:
        frames = [
            RawHoldTelemetry("VY-4", "TRW-1", "H1", 1, 100, "EMPTY", 0.0, 10.0, 25.0, 0.0, 0.0, 0.0),
            RawHoldTelemetry("VY-4", "TRW-1", "H2", 2, 110, "PORT_STANDBY", 10.0, 10.0, 25.0, 0.0, 0.0, 0.0),
        ]
        masker = EmptyBayMasker()
        stabilized, stats = masker.mask_and_stabilize(_tagged_list(frames), CalibrationProfile())
        self.assertEqual(stats.active_count, 0)
        self.assertEqual(stats.masked_count, 2)
        self.assertEqual(stats.total_weight, 0.0)
        self.assertEqual(stats.scales, (1.0, 1.0, 1.0, 1.0))
        self.assertTrue(all(not s.is_active for s in stabilized))

    def test_extreme_scale_norm_prevents_overflow_and_underflow(self) -> None:
        huge = [3e160, 4e160]
        tiny = [3e-160, 4e-160]
        self.assertAlmostEqual(scaled_l2_norm(huge) / 5e160, 1.0, places=12)
        self.assertAlmostEqual(scaled_l2_norm(tiny) / 5e-160, 1.0, places=12)
        self.assertEqual(scaled_l2_norm([0.0, 0.0]), 0.0)

    def test_calibration_profile_parameter_propagation_alters_features(self) -> None:
        frames = [
            RawHoldTelemetry("VY-5", "TRW-1", "H1", 1, 100, "LADEN", 20.0, -61.0, 25.0, 0.6, 0.0, 60.0),
        ]
        masker = EmptyBayMasker()
        tagged = _tagged_list(frames)
        s1 = masker.mask_records(tagged, CalibrationProfile("cal-v1", brine_offset_c=-60.0, compressor_gain=1.0))
        s2 = masker.mask_records(tagged, CalibrationProfile("cal-v2", brine_offset_c=-55.0, compressor_gain=1.5))
        self.assertNotAlmostEqual(s1[0].features[0], s2[0].features[0])
        self.assertNotAlmostEqual(s1[0].target_kw, s2[0].target_kw)


if __name__ == "__main__":
    unittest.main()
