"""Multi-mode equivalence reconciler and tracemalloc throughput benchmark."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from trawler_reefer_align.brine_spike_fence import BrineSpikeFence
from trawler_reefer_align.compressor_decay_step import (
    CompressorDecayStepper,
    CompressorModelState,
)
from trawler_reefer_align.empty_bay_mask import CalibrationProfile, EmptyBayMasker
from trawler_reefer_align.reefer_load_reduce import ReeferLoadReducer
from trawler_reefer_align.voyage_hold_ingest import (
    HoldTelemetryIngestor,
    RawHoldTelemetry,
    VoyageWindowPolicy,
)

from .contracts import BenchRunReport, ParityVerificationReport


class HoldReconcileBench:
    """Verifies exact shard/batch parity and measures streaming fleet throughput."""

    def __init__(self) -> None:
        self._ingestor = HoldTelemetryIngestor()
        self._masker = EmptyBayMasker()
        self._reducer = ReeferLoadReducer()
        self._stepper = CompressorDecayStepper()

    @staticmethod
    def generate_fleet_frames(
        item_count: int,
        seed: int = 42,
        include_empty_bays: bool = True,
        include_defrost_surges: bool = True,
        base_epoch: int = 1770000000,
    ) -> list[RawHoldTelemetry]:
        """Generate realistic synthetic pelagic trawler hold telemetry frames."""
        if item_count <= 0:
            raise ValueError(f"item_count must be > 0, got {item_count}")
        rng = random.Random(seed)
        vessels = ("TRW-701", "TRW-702", "TRW-703", "TRW-704")
        slots = ("HOLD-A1", "HOLD-A2", "HOLD-B1", "HOLD-B2", "HOLD-C1")
        frames: list[RawHoldTelemetry] = []

        for idx in range(item_count):
            voyage_num = (idx // 24) + 1
            voyage_id = f"VY-2026-{voyage_num:03d}"
            vessel_id = vessels[idx % len(vessels)]
            hold_slot = slots[(idx // len(vessels)) % len(slots)]
            epoch = base_epoch + idx * 120

            if include_empty_bays and idx % 7 == 5:
                frames.append(
                    RawHoldTelemetry(
                        voyage_id=voyage_id,
                        vessel_id=vessel_id,
                        hold_slot=hold_slot,
                        seq_no=idx,
                        epoch_sec=epoch,
                        hold_status="EMPTY" if idx % 2 == 0 else "PORT_STANDBY",
                        cargo_tons=0.0,
                        brine_temp_c=19.5,
                        ambient_sea_c=28.0,
                        compressor_duty=0.0,
                        defrost_delta_c=0.0,
                        target_kw=999.0,
                        is_padding=(idx % 14 == 5),
                    )
                )
                continue

            if include_empty_bays and idx % 13 == 11:
                frames.append(
                    RawHoldTelemetry(
                        voyage_id=voyage_id,
                        vessel_id=vessel_id,
                        hold_slot=hold_slot,
                        seq_no=idx,
                        epoch_sec=epoch,
                        hold_status="CHILL",
                        cargo_tons=18.5,
                        brine_temp_c=-999.0,
                        ambient_sea_c=24.0,
                        compressor_duty=0.4,
                        defrost_delta_c=0.0,
                        target_kw=120.0,
                        is_padding=False,
                    )
                )
                continue

            cargo = round(12.0 + rng.uniform(2.0, 48.0), 3)
            brine = round(-62.0 + rng.uniform(-3.5, 4.5), 3)
            ambient = round(18.0 + rng.uniform(0.0, 12.0), 3)
            duty = round(min(1.0, max(0.15, 0.45 + 0.012 * (ambient - brine) / 10.0 + rng.uniform(-0.1, 0.1))), 4)
            is_defrost = include_defrost_surges and (idx % 19 == 0)
            defrost_delta = round(rng.uniform(13.0, 18.0), 2) if is_defrost else round(rng.uniform(0.0, 2.5), 2)
            base_kw = 28.0 + 42.0 * duty + 0.45 * cargo + 0.3 * (ambient - brine)
            target_kw = round(base_kw + (45.0 if is_defrost else rng.uniform(-1.5, 1.5)), 4)

            frames.append(
                RawHoldTelemetry(
                    voyage_id=voyage_id,
                    vessel_id=vessel_id,
                    hold_slot=hold_slot,
                    seq_no=idx,
                    epoch_sec=epoch,
                    hold_status="DEFROST" if is_defrost else "LADEN",
                    cargo_tons=cargo,
                    brine_temp_c=brine,
                    ambient_sea_c=ambient,
                    compressor_duty=duty,
                    defrost_delta_c=defrost_delta,
                    target_kw=target_kw,
                    is_padding=False,
                )
            )
        return frames

    def verify_four_mode_parity(
        self,
        frames: Sequence[RawHoldTelemetry],
        calibration: CalibrationProfile | None = None,
        initial_state: CompressorModelState | None = None,
        micro_batch_size: int = 5,
    ) -> ParityVerificationReport:
        """Verify exact equivalence across single-item, micro-batch, full, and shuffled shards."""
        cal = calibration or CalibrationProfile()
        state0 = initial_state or self._stepper.initial_state(cal.version_id)

        tagged, _ = self._ingestor.validate_and_tag(frames, VoyageWindowPolicy(), canonical_order=True)
        stabilized, stats = self._masker.mask_and_stabilize(tagged, cal)

        fence = BrineSpikeFence(active_version=cal.version_id)
        preds = [self._stepper.predict_kw(state0, s.features) if s.is_active else 0.0 for s in stabilized]
        fence_res = fence.evaluate_samples(stabilized, predicted_targets=preds)
        atten = fence_res.attenuation_map

        # Mode A: single-item reduction
        single_shards = [
            self._reducer.fold_samples([sample], cal.version_id, attenuation_map=atten)
            for sample in stabilized
        ]
        shard_single = self._reducer.merge_shards(single_shards)

        # Mode B: micro-batch reduction
        micro_shards = [
            self._reducer.fold_samples(
                stabilized[i : i + micro_batch_size], cal.version_id, attenuation_map=atten
            )
            for i in range(0, len(stabilized), micro_batch_size)
        ]
        shard_micro = self._reducer.merge_shards(micro_shards)

        # Mode C: full-batch reduction
        shard_full = self._reducer.fold_samples(stabilized, cal.version_id, attenuation_map=atten)

        # Mode D: shuffled order multi-vessel shard reduction
        rng = random.Random(1337)
        shuffled = list(stabilized)
        rng.shuffle(shuffled)
        by_vessel: dict[str, list] = {}
        for sample in shuffled:
            by_vessel.setdefault(sample.vessel_id, []).append(sample)
        vessel_shards = [
            self._reducer.fold_samples(chunk, cal.version_id, attenuation_map=atten)
            for _, chunk in sorted(by_vessel.items(), reverse=True)
        ]
        shard_shuffled = self._reducer.merge_shards(vessel_shards)

        # Empty-bay zero-contribution comparison: append arbitrary garbage empty/padding bays
        extra_empty = [
            RawHoldTelemetry(
                voyage_id="VY-PAD-999",
                vessel_id="TRW-PAD",
                hold_slot="HOLD-PAD",
                seq_no=900000 + offset,
                epoch_sec=1770999000 + offset,
                hold_status="EMPTY" if offset % 2 == 0 else "PORT_STANDBY",
                cargo_tons=0.0,
                brine_temp_c=1e6,
                ambient_sea_c=-1e6,
                compressor_duty=0.0,
                defrost_delta_c=500.0,
                target_kw=1e9,
                is_padding=(offset % 2 == 1),
            )
            for offset in range(6)
        ]
        tagged_padded, _ = self._ingestor.validate_and_tag(
            list(frames) + extra_empty, VoyageWindowPolicy(), canonical_order=True
        )
        stabilized_padded, _ = self._masker.mask_and_stabilize(tagged_padded, cal)
        fence_padded = BrineSpikeFence(active_version=cal.version_id)
        preds_padded = [
            self._stepper.predict_kw(state0, s.features) if s.is_active else 0.0
            for s in stabilized_padded
        ]
        atten_padded = fence_padded.evaluate_samples(
            stabilized_padded, predicted_targets=preds_padded
        ).attenuation_map
        shard_padded = self._reducer.fold_samples(
            stabilized_padded, cal.version_id, attenuation_map=atten_padded
        )

        grad_full = self._reducer.gradient_from_shard(shard_full, state0.weights, state0.bias)
        step_full = self._stepper.apply_gradient_step(state0, grad_full)

        mode_shards = {
            "single": shard_single,
            "micro": shard_micro,
            "full": shard_full,
            "shuffled": shard_shuffled,
        }
        max_grad_diff = 0.0
        max_loss_diff = 0.0
        max_weight_diff = 0.0

        for shard in mode_shards.values():
            g = self._reducer.gradient_from_shard(shard, state0.weights, state0.bias)
            s = self._stepper.apply_gradient_step(state0, g)
            max_grad_diff = max(
                max_grad_diff,
                abs(g.grad_bias - grad_full.grad_bias),
                *(abs(a - b) for a, b in zip(g.grad_weights, grad_full.grad_weights)),
            )
            max_loss_diff = max(max_loss_diff, abs(g.weighted_mse - grad_full.weighted_mse))
            max_weight_diff = max(
                max_weight_diff,
                abs(s.state.bias - step_full.state.bias),
                *(abs(a - b) for a, b in zip(s.state.weights, step_full.state.weights)),
            )

        grad_padded = self._reducer.gradient_from_shard(shard_padded, state0.weights, state0.bias)
        step_padded = self._stepper.apply_gradient_step(state0, grad_padded)
        empty_mask_diff = max(
            abs(step_padded.state.bias - step_full.state.bias),
            abs(grad_padded.weighted_mse - grad_full.weighted_mse),
            *(abs(a - b) for a, b in zip(step_padded.state.weights, step_full.state.weights)),
        )

        mode_digests = {name: shard.shard_digest for name, shard in mode_shards.items()}
        digests_match = len(set(mode_digests.values())) == 1 and shard_padded.shard_digest == shard_full.shard_digest
        passed = (
            digests_match
            and max_weight_diff <= 1e-12
            and max_grad_diff <= 1e-12
            and max_loss_diff <= 1e-12
            and empty_mask_diff <= 1e-12
        )

        return ParityVerificationReport(
            passed=passed,
            active_count=stats.active_count,
            masked_count=stats.masked_count,
            max_weight_diff=max_weight_diff,
            max_grad_diff=max_grad_diff,
            max_loss_diff=max_loss_diff,
            empty_mask_diff=empty_mask_diff,
            digests_match=digests_match,
            mode_digests=mode_digests,
            final_weights=step_full.state.weights,
            final_bias=step_full.state.bias,
        )

    def run_streaming_bench(
        self,
        item_count: int = 400,
        seed: int = 42,
    ) -> BenchRunReport:
        """Execute parity and tracemalloc memory bench on N synthetic telemetry frames."""
        frames = self.generate_fleet_frames(item_count=item_count, seed=seed)
        cal = CalibrationProfile()

        tracemalloc.start()
        t0 = time.perf_counter()
        parity = self.verify_four_mode_parity(frames, calibration=cal)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        items_per_sec = item_count / max(elapsed_ms / 1000.0, 1e-6)
        return BenchRunReport(
            item_count=item_count,
            active_count=parity.active_count,
            masked_count=parity.masked_count,
            elapsed_ms=elapsed_ms,
            items_per_sec=items_per_sec,
            peak_memory_kib=peak_bytes / 1024.0,
            parity=parity,
        )
