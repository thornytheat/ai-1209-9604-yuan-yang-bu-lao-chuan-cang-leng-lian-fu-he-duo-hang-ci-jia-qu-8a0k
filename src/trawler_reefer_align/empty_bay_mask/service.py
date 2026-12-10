"""Empty-bay zero-contribution masking, offset-safe moments, and variance guard."""

from __future__ import annotations

import math
from typing import Sequence

from trawler_reefer_align.voyage_hold_ingest.contracts import TaggedHoldRecord

from .contracts import (
    FEATURE_COUNT,
    BayMaskConfig,
    CalibrationProfile,
    MaskedHoldSample,
    ThermalFeatureStats,
)


def _compensated_sum(values: Sequence[float]) -> float:
    """Two-component error-free compensated summation for deterministic totals."""
    total = 0.0
    comp = 0.0
    for val in values:
        nxt = total + val
        if abs(total) >= abs(val):
            comp += (total - nxt) + val
        else:
            comp += (val - nxt) + total
        total = nxt
    return total + comp


def scaled_l2_norm(values: Sequence[float]) -> float:
    """Compute overflow- and underflow-safe Euclidean norm via max-abs rescaling."""
    if not values:
        return 0.0
    peak = max(abs(v) for v in values)
    if peak == 0.0:
        return 0.0
    scaled_sq = _compensated_sum([(v / peak) ** 2 for v in values])
    return peak * math.sqrt(max(0.0, scaled_sq))


class EmptyBayMasker:
    """Applies strict zero masking to empty/padded bays and stabilizes thermal features."""

    def __init__(self, config: BayMaskConfig | None = None) -> None:
        self._config = config or BayMaskConfig()

    @staticmethod
    def extract_raw_features(
        record: TaggedHoldRecord, calibration: CalibrationProfile
    ) -> tuple[float, float, float, float]:
        """Map an active tagged record into centered physical thermal features."""
        if not record.is_active or record.effective_weight <= 0.0:
            return (0.0, 0.0, 0.0, 0.0)
        f0 = (record.brine_temp_c - calibration.brine_offset_c) / 10.0
        f1 = (record.ambient_sea_c - record.brine_temp_c) * calibration.ambient_coeff / 40.0
        f2 = record.compressor_duty * calibration.compressor_gain
        f3 = math.log1p(record.cargo_tons) / 5.0
        return (f0, f1, f2, f3)

    def mask_records(
        self,
        records: Sequence[TaggedHoldRecord],
        calibration: CalibrationProfile,
    ) -> list[MaskedHoldSample]:
        """Build masked feature samples where inactive bays carry exact zero mass."""
        samples: list[MaskedHoldSample] = []
        for rec in records:
            if not rec.is_active or rec.effective_weight <= 0.0:
                samples.append(
                    MaskedHoldSample(
                        canonical_key=rec.canonical_key(),
                        voyage_id=rec.voyage_id,
                        vessel_id=rec.vessel_id,
                        hold_slot=rec.hold_slot,
                        seq_no=rec.seq_no,
                        epoch_sec=rec.epoch_sec,
                        rule_version=calibration.version_id,
                        is_active=False,
                        mask_value=0.0,
                        weight=0.0,
                        features=(0.0, 0.0, 0.0, 0.0),
                        target_kw=0.0,
                        defrost_delta_c=0.0,
                    )
                )
            else:
                feats = self.extract_raw_features(rec, calibration)
                samples.append(
                    MaskedHoldSample(
                        canonical_key=rec.canonical_key(),
                        voyage_id=rec.voyage_id,
                        vessel_id=rec.vessel_id,
                        hold_slot=rec.hold_slot,
                        seq_no=rec.seq_no,
                        epoch_sec=rec.epoch_sec,
                        rule_version=calibration.version_id,
                        is_active=True,
                        mask_value=1.0,
                        weight=float(rec.effective_weight),
                        features=feats,
                        target_kw=float(rec.target_kw) / calibration.compressor_gain,
                        defrost_delta_c=float(rec.defrost_delta_c),
                    )
                )
        return samples

    def compute_weighted_stats(
        self,
        samples: Sequence[MaskedHoldSample],
        rule_version: str,
    ) -> ThermalFeatureStats:
        """Compute offset-safe weighted moments over active unmasked samples only."""
        active = sorted(
            (s for s in samples if s.is_active and s.mask_value > 0.0 and s.weight > 0.0),
            key=lambda s: s.canonical_key,
        )
        masked_count = len(samples) - len(active)
        if not active:
            return ThermalFeatureStats(
                rule_version=rule_version,
                active_count=0,
                masked_count=masked_count,
                total_weight=0.0,
                means=(0.0, 0.0, 0.0, 0.0),
                variances=(0.0, 0.0, 0.0, 0.0),
                scales=(1.0, 1.0, 1.0, 1.0),
                zero_variance_flags=(True, True, True, True),
            )

        weights = [s.weight for s in active]
        weight_peak = max(weights)
        scaled_weights = [w / weight_peak for w in weights]
        scaled_weight_sum = _compensated_sum(scaled_weights)
        total_weight = weight_peak * scaled_weight_sum

        means: list[float] = []
        variances: list[float] = []
        scales: list[float] = []
        zero_flags: list[bool] = []
        floor_sq = self._config.std_floor ** 2

        for col in range(FEATURE_COUNT):
            col_vals = [s.features[col] for s in active]
            anchor = col_vals[0]
            # Shift by first active bay value to prevent large-offset cancellation.
            deltas = [val - anchor for val in col_vals]
            delta_peak = max(abs(d) for d in deltas)
            if delta_peak == 0.0:
                mean = anchor
                var = 0.0
            else:
                weighted_delta = _compensated_sum(
                    [sw * (d / delta_peak) for sw, d in zip(scaled_weights, deltas)]
                )
                mean = anchor + delta_peak * (weighted_delta / scaled_weight_sum)
                centered = [val - mean for val in col_vals]
                c_peak = max(abs(c) for c in centered)
                if c_peak == 0.0:
                    var = 0.0
                else:
                    sq_num = _compensated_sum(
                        [sw * ((c / c_peak) ** 2) for sw, c in zip(scaled_weights, centered)]
                    )
                    var = max(0.0, (c_peak * c_peak) * (sq_num / scaled_weight_sum))

            is_flat = var <= floor_sq
            scale = 1.0 if is_flat else math.sqrt(var)
            means.append(mean)
            variances.append(0.0 if is_flat else var)
            scales.append(scale)
            zero_flags.append(is_flat)

        return ThermalFeatureStats(
            rule_version=rule_version,
            active_count=len(active),
            masked_count=masked_count,
            total_weight=total_weight,
            means=(means[0], means[1], means[2], means[3]),
            variances=(variances[0], variances[1], variances[2], variances[3]),
            scales=(scales[0], scales[1], scales[2], scales[3]),
            zero_variance_flags=(
                zero_flags[0],
                zero_flags[1],
                zero_flags[2],
                zero_flags[3],
            ),
        )

    def stabilize_samples(
        self,
        samples: Sequence[MaskedHoldSample],
        stats: ThermalFeatureStats,
    ) -> list[MaskedHoldSample]:
        """Standardize active sample features while preserving exact zero on masked bays."""
        out: list[MaskedHoldSample] = []
        for sample in samples:
            if not sample.is_active or sample.mask_value <= 0.0 or sample.weight <= 0.0:
                out.append(
                    MaskedHoldSample(
                        canonical_key=sample.canonical_key,
                        voyage_id=sample.voyage_id,
                        vessel_id=sample.vessel_id,
                        hold_slot=sample.hold_slot,
                        seq_no=sample.seq_no,
                        epoch_sec=sample.epoch_sec,
                        rule_version=sample.rule_version,
                        is_active=False,
                        mask_value=0.0,
                        weight=0.0,
                        features=(0.0, 0.0, 0.0, 0.0),
                        target_kw=0.0,
                        defrost_delta_c=0.0,
                    )
                )
                continue

            normed: list[float] = []
            for col in range(FEATURE_COUNT):
                if stats.zero_variance_flags[col]:
                    normed.append(0.0)
                else:
                    normed.append((sample.features[col] - stats.means[col]) / stats.scales[col])
            out.append(
                MaskedHoldSample(
                    canonical_key=sample.canonical_key,
                    voyage_id=sample.voyage_id,
                    vessel_id=sample.vessel_id,
                    hold_slot=sample.hold_slot,
                    seq_no=sample.seq_no,
                    epoch_sec=sample.epoch_sec,
                    rule_version=sample.rule_version,
                    is_active=True,
                    mask_value=1.0,
                    weight=sample.weight,
                    features=(normed[0], normed[1], normed[2], normed[3]),
                    target_kw=sample.target_kw,
                    defrost_delta_c=sample.defrost_delta_c,
                )
            )
        return out

    def mask_and_stabilize(
        self,
        records: Sequence[TaggedHoldRecord],
        calibration: CalibrationProfile,
        stats: ThermalFeatureStats | None = None,
    ) -> tuple[list[MaskedHoldSample], ThermalFeatureStats]:
        """Mask inactive bays, compute or reuse active stats, and standardize features."""
        masked = self.mask_records(records, calibration)
        active_stats = stats or self.compute_weighted_stats(masked, calibration.version_id)
        stabilized = self.stabilize_samples(masked, active_stats)
        return stabilized, active_stats
