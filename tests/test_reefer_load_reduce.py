"""Unit tests for deterministic load feature folding and shard-order equivalence."""

import random
import unittest

from trawler_reefer_align.empty_bay_mask import CalibrationProfile, EmptyBayMasker
from trawler_reefer_align.reefer_load_reduce import ReeferLoadReducer, ShardVersionMismatchError
from trawler_reefer_align.voyage_hold_ingest import HoldTelemetryIngestor, RawHoldTelemetry


def _build_samples(count: int = 18, version: str = "cal-v1"):
    rng = random.Random(99)
    frames = []
    for idx in range(count):
        frames.append(
            RawHoldTelemetry(
                voyage_id=f"VY-{idx // 6}",
                vessel_id=f"TRW-{idx % 3}",
                hold_slot=f"H-{idx % 2}",
                seq_no=idx,
                epoch_sec=1770000000 + idx * 60,
                hold_status="EMPTY" if idx % 5 == 4 else "LADEN",
                cargo_tons=0.0 if idx % 5 == 4 else round(10.0 + rng.uniform(1.0, 30.0), 3),
                brine_temp_c=round(-62.0 + rng.uniform(-2.0, 3.0), 3),
                ambient_sea_c=round(20.0 + rng.uniform(0.0, 10.0), 3),
                compressor_duty=round(rng.uniform(0.2, 0.9), 4),
                defrost_delta_c=round(rng.uniform(0.0, 2.0), 2),
                target_kw=round(40.0 + rng.uniform(5.0, 50.0), 3),
            )
        )
    tagged, _ = HoldTelemetryIngestor().validate_and_tag(frames)
    cal = CalibrationProfile(version_id=version)
    stabilized, _ = EmptyBayMasker().mask_and_stabilize(tagged, cal)
    return stabilized


class TestReeferLoadReduce(unittest.TestCase):
    def test_single_micro_full_and_shuffled_shard_equivalence(self) -> None:
        samples = _build_samples(24)
        reducer = ReeferLoadReducer()
        w = (1.5, -0.8, 3.2, 0.7)
        b = 12.0

        shard_full = reducer.fold_samples(samples, "cal-v1")
        shard_single = reducer.merge_shards([reducer.fold_samples([s], "cal-v1") for s in samples])
        shard_micro = reducer.merge_shards(
            [reducer.fold_samples(samples[i : i + 5], "cal-v1") for i in range(0, len(samples), 5)]
        )

        shuffled = list(samples)
        random.Random(777).shuffle(shuffled)
        shard_shuffled = reducer.merge_shards(
            [reducer.fold_samples(shuffled[i : i + 3], "cal-v1") for i in range(0, len(shuffled), 3)]
        )

        g_full = reducer.gradient_from_shard(shard_full, w, b)
        for other in (shard_single, shard_micro, shard_shuffled):
            self.assertEqual(other.shard_digest, shard_full.shard_digest)
            g_other = reducer.gradient_from_shard(other, w, b)
            self.assertEqual(g_other.grad_weights, g_full.grad_weights)
            self.assertEqual(g_other.grad_bias, g_full.grad_bias)
            self.assertEqual(g_other.weighted_mse, g_full.weighted_mse)

    def test_masked_samples_have_zero_effect_on_folded_shard_and_gradient(self) -> None:
        samples = _build_samples(15)
        active_only = [s for s in samples if s.is_active]
        reducer = ReeferLoadReducer()
        s_all = reducer.fold_samples(samples, "cal-v1")
        s_active = reducer.fold_samples(active_only, "cal-v1")
        self.assertEqual(s_all.shard_digest, s_active.shard_digest)
        self.assertEqual(s_all.total_weight, s_active.total_weight)
        self.assertEqual(
            reducer.gradient_from_shard(s_all, (1.0, 1.0, 1.0, 1.0), 0.0).grad_weights,
            reducer.gradient_from_shard(s_active, (1.0, 1.0, 1.0, 1.0), 0.0).grad_weights,
        )

    def test_merging_mismatched_rule_version_shards_raises(self) -> None:
        reducer = ReeferLoadReducer()
        s1 = reducer.fold_samples(_build_samples(6, version="cal-v1"), "cal-v1")
        s2 = reducer.fold_samples(_build_samples(6, version="cal-v2"), "cal-v2")
        with self.assertRaises(ShardVersionMismatchError):
            reducer.merge_shards([s1, s2])

    def test_empty_shard_produces_zero_gradient_and_zero_loss(self) -> None:
        reducer = ReeferLoadReducer()
        empty = reducer.empty_shard("cal-v1")
        grad = reducer.gradient_from_shard(empty, (2.0, -1.0, 0.5, 0.2), 5.0)
        self.assertEqual(grad.active_count, 0)
        self.assertEqual(grad.grad_weights, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(grad.grad_bias, 0.0)
        self.assertEqual(grad.weighted_mse, 0.0)

    def test_attenuation_map_scales_sample_contribution_deterministically(self) -> None:
        samples = _build_samples(10)
        active = [s for s in samples if s.is_active]
        reducer = ReeferLoadReducer()
        atten = {active[0].canonical_key: 0.25}
        shard_base = reducer.fold_samples(active, "cal-v1")
        shard_atten = reducer.fold_samples(active, "cal-v1", attenuation_map=atten)
        expected_delta = active[0].weight * 0.75
        self.assertAlmostEqual(
            float(shard_base.total_weight - shard_atten.total_weight),
            expected_delta,
            places=9,
        )

    def test_extreme_target_scale_does_not_overflow_decimal_reducer(self) -> None:
        frames = [
            RawHoldTelemetry("VY-X", "TRW-1", "H1", 1, 100, "LADEN", 20.0, -60.0, 22.0, 0.4, 0.0, 1e155),
            RawHoldTelemetry("VY-X", "TRW-1", "H2", 2, 110, "LADEN", 20.0, -58.0, 26.0, 0.8, 0.0, 2e155),
        ]
        tagged, _ = HoldTelemetryIngestor().validate_and_tag(frames)
        stabilized, _ = EmptyBayMasker().mask_and_stabilize(tagged, CalibrationProfile())
        reducer = ReeferLoadReducer()
        shard = reducer.fold_samples(stabilized, "cal-v1")
        grad = reducer.gradient_from_shard(shard, (0.0, 0.0, 0.0, 0.0), 0.0)
        self.assertAlmostEqual(grad.grad_bias / -1.5e155, 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
