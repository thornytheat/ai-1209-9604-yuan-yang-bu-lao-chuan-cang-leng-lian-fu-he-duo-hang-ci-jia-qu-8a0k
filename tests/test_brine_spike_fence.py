"""Unit tests for defrost surge gating, residual attenuation, and version isolation."""

import unittest

from trawler_reefer_align.brine_spike_fence import (
    BrineSpikeFence,
    FenceHorizonLeakError,
    FenceVersionMismatchError,
    SpikeFenceConfig,
)
from trawler_reefer_align.empty_bay_mask import CalibrationProfile, EmptyBayMasker
from trawler_reefer_align.reefer_load_reduce import ReeferLoadReducer
from trawler_reefer_align.voyage_hold_ingest import HoldTelemetryIngestor, RawHoldTelemetry


def _make_samples(version: str = "cal-v1"):
    frames = [
        RawHoldTelemetry("VY-10", "TRW-1", "H1", 1, 1000, "LADEN", 20.0, -60.0, 22.0, 0.5, 1.0, 50.0),
        RawHoldTelemetry("VY-10", "TRW-1", "H2", 2, 1060, "DEFROST", 20.0, -48.0, 22.0, 0.8, 15.0, 95.0),
        RawHoldTelemetry("VY-11", "TRW-2", "H1", 3, 1120, "LADEN", 25.0, -59.0, 25.0, 0.6, 0.5, 120.0),
        RawHoldTelemetry("VY-11", "TRW-2", "H2", 4, 1180, "EMPTY", 0.0, 12.0, 25.0, 0.0, 25.0, 500.0),
    ]
    tagged, _ = HoldTelemetryIngestor().validate_and_tag(frames)
    return EmptyBayMasker().mask_records(tagged, CalibrationProfile(version_id=version))


class TestBrineSpikeFence(unittest.TestCase):
    def test_defrost_surge_and_residual_spikes_are_attenuated(self) -> None:
        samples = _make_samples("cal-v1")
        fence = BrineSpikeFence("cal-v1", SpikeFenceConfig(defrost_delta_threshold=12.0, surge_huber_delta=4.0, attenuation_factor=0.25))
        preds = [50.0, 55.0, 50.0, 0.0]
        res = fence.evaluate_samples(samples, predicted_targets=preds)

        self.assertEqual(res.active_evaluated, 3)
        self.assertEqual(res.surge_flagged_count, 2)
        self.assertEqual(res.attenuation_map[samples[0].canonical_key], 1.0)
        self.assertLessEqual(res.attenuation_map[samples[1].canonical_key], 0.25)
        self.assertLess(res.attenuation_map[samples[2].canonical_key], 0.1)
        self.assertNotIn(samples[3].canonical_key, res.attenuation_map)

    def test_mismatched_rule_version_sample_is_blocked(self) -> None:
        samples_v2 = _make_samples("cal-v2")
        fence = BrineSpikeFence("cal-v1")
        with self.assertRaises(FenceVersionMismatchError):
            fence.evaluate_samples(samples_v2)

    def test_horizon_fence_blocks_future_epoch_samples(self) -> None:
        samples = _make_samples("cal-v1")
        cfg = SpikeFenceConfig(max_horizon_epoch=1100)
        fence = BrineSpikeFence("cal-v1", cfg)
        with self.assertRaises(FenceHorizonLeakError):
            fence.evaluate_samples(samples)

    def test_purge_voyage_clears_retracted_voyage_surge_buffer(self) -> None:
        samples = _make_samples("cal-v1")
        fence = BrineSpikeFence("cal-v1")
        fence.evaluate_samples(samples, predicted_targets=[50.0, 50.0, 50.0, 0.0])
        snap_before = fence.snapshot()
        self.assertEqual(snap_before.voyage_surge_counts["VY-10"], 1)
        self.assertEqual(snap_before.voyage_surge_counts["VY-11"], 1)

        removed = fence.purge_voyage("VY-10", "cal-v1")
        self.assertEqual(removed, 1)
        snap_after = fence.snapshot()
        self.assertNotIn("VY-10", snap_after.voyage_surge_counts)
        self.assertEqual(snap_after.voyage_surge_counts["VY-11"], 1)

    def test_rollback_isolation_drops_superseded_version_state(self) -> None:
        fence = BrineSpikeFence("cal-v1")
        s1 = _make_samples("cal-v1")
        fence.evaluate_samples(s1, predicted_targets=[50.0, 50.0, 50.0, 0.0])

        fence.set_active_version("cal-v2")
        s2 = _make_samples("cal-v2")
        fence.evaluate_samples(s2, predicted_targets=[50.0, 50.0, 50.0, 0.0])
        self.assertEqual(fence.snapshot().tracked_versions, ("cal-v1", "cal-v2"))

        dropped = fence.isolate_rollback("cal-v1", ("cal-v2",))
        self.assertEqual(dropped, ["cal-v2"])
        self.assertEqual(fence.active_version, "cal-v1")
        self.assertEqual(fence.snapshot().tracked_versions, ("cal-v1",))

    def test_shard_lineage_verification_rejects_stale_version_shard(self) -> None:
        samples_v2 = _make_samples("cal-v2")
        shard_v2 = ReeferLoadReducer().fold_samples(samples_v2, "cal-v2")
        fence = BrineSpikeFence("cal-v1")
        with self.assertRaises(FenceVersionMismatchError):
            fence.verify_shard_lineage(shard_v2)


if __name__ == "__main__":
    unittest.main()
