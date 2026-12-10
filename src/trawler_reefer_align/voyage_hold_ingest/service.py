"""Voyage window boundary cutter, schema validator, and empty-bay tagging service."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Sequence

from .contracts import (
    INACTIVE_HOLD_STATUSES,
    VALID_HOLD_STATUSES,
    DuplicateSlotConflictError,
    FutureWindowLeakError,
    IngestBatchSummary,
    IngestValidationError,
    RawHoldTelemetry,
    TaggedHoldRecord,
    VoyageWindowPolicy,
)


class HoldTelemetryIngestor:
    """Validates, window-cuts, deduplicates, and tags trawler hold telemetry frames."""

    def __init__(self, default_policy: VoyageWindowPolicy | None = None) -> None:
        self._default_policy = default_policy or VoyageWindowPolicy()

    @staticmethod
    def _is_sentinel(value: float, sentinels: tuple[float, ...]) -> bool:
        if not math.isfinite(value):
            return False
        return any(math.isclose(value, mark, rel_tol=0.0, abs_tol=1e-9) for mark in sentinels)

    @staticmethod
    def _validate_identifiers(frame: RawHoldTelemetry) -> None:
        if not frame.voyage_id or not frame.voyage_id.strip():
            raise IngestValidationError("voyage_id must be a non-empty string")
        if not frame.vessel_id or not frame.vessel_id.strip():
            raise IngestValidationError("vessel_id must be a non-empty string")
        if not frame.hold_slot or not frame.hold_slot.strip():
            raise IngestValidationError("hold_slot must be a non-empty string")
        if frame.seq_no < 0:
            raise IngestValidationError(f"seq_no must be >= 0, got {frame.seq_no}")
        if frame.epoch_sec < 0:
            raise IngestValidationError(f"epoch_sec must be >= 0, got {frame.epoch_sec}")
        if frame.hold_status not in VALID_HOLD_STATUSES:
            raise IngestValidationError(f"unsupported hold_status: {frame.hold_status!r}")

    def _classify_inactive_reason(
        self, frame: RawHoldTelemetry, policy: VoyageWindowPolicy
    ) -> str:
        if frame.is_padding:
            return "PADDING"
        if frame.hold_status in INACTIVE_HOLD_STATUSES:
            return "EMPTY_STATUS"
        if not math.isfinite(frame.cargo_tons):
            raise IngestValidationError("cargo_tons must be finite")
        if frame.cargo_tons < 0.0:
            raise IngestValidationError(f"cargo_tons cannot be negative: {frame.cargo_tons}")
        if frame.cargo_tons == 0.0:
            return "ZERO_CARGO"
        sensor_fields = (
            frame.brine_temp_c,
            frame.ambient_sea_c,
            frame.compressor_duty,
            frame.target_kw,
        )
        if any(self._is_sentinel(val, policy.missing_sentinels) for val in sensor_fields):
            return "SENTINEL_MISSING"
        return ""

    @staticmethod
    def _validate_active_numerics(
        frame: RawHoldTelemetry, policy: VoyageWindowPolicy
    ) -> None:
        numeric_map = {
            "cargo_tons": frame.cargo_tons,
            "brine_temp_c": frame.brine_temp_c,
            "ambient_sea_c": frame.ambient_sea_c,
            "compressor_duty": frame.compressor_duty,
            "defrost_delta_c": frame.defrost_delta_c,
            "target_kw": frame.target_kw,
        }
        for name, val in numeric_map.items():
            if not math.isfinite(val):
                raise IngestValidationError(f"active hold field {name} is non-finite: {val}")
            if abs(val) > policy.max_scale_magnitude:
                raise IngestValidationError(
                    f"active hold field {name} exceeds magnitude fence: {val}"
                )
        if not (0.0 <= frame.compressor_duty <= 1.0):
            raise IngestValidationError(
                f"compressor_duty must be in [0.0, 1.0], got {frame.compressor_duty}"
            )
        if frame.defrost_delta_c < 0.0:
            raise IngestValidationError(
                f"defrost_delta_c must be >= 0.0, got {frame.defrost_delta_c}"
            )
        if not (policy.min_hold_temp_c <= frame.brine_temp_c <= policy.max_hold_temp_c):
            raise IngestValidationError(
                f"brine_temp_c {frame.brine_temp_c} out of range "
                f"[{policy.min_hold_temp_c}, {policy.max_hold_temp_c}]"
            )

    def _to_tagged_record(
        self, frame: RawHoldTelemetry, policy: VoyageWindowPolicy
    ) -> TaggedHoldRecord:
        reason = self._classify_inactive_reason(frame, policy)
        if reason:
            # Inactive bays, padded slots, and sentinel frames are sanitized to exact zero
            # payload so downstream reducers cannot accidentally consume unmasked values.
            return TaggedHoldRecord(
                voyage_id=frame.voyage_id,
                vessel_id=frame.vessel_id,
                hold_slot=frame.hold_slot,
                seq_no=frame.seq_no,
                epoch_sec=frame.epoch_sec,
                hold_status=frame.hold_status,
                cargo_tons=0.0,
                brine_temp_c=0.0,
                ambient_sea_c=0.0,
                compressor_duty=0.0,
                defrost_delta_c=0.0,
                target_kw=0.0,
                is_active=False,
                inactive_reason=reason,
                effective_weight=0.0,
            )
        self._validate_active_numerics(frame, policy)
        return TaggedHoldRecord(
            voyage_id=frame.voyage_id,
            vessel_id=frame.vessel_id,
            hold_slot=frame.hold_slot,
            seq_no=frame.seq_no,
            epoch_sec=frame.epoch_sec,
            hold_status=frame.hold_status,
            cargo_tons=float(frame.cargo_tons),
            brine_temp_c=float(frame.brine_temp_c),
            ambient_sea_c=float(frame.ambient_sea_c),
            compressor_duty=float(frame.compressor_duty),
            defrost_delta_c=float(frame.defrost_delta_c),
            target_kw=float(frame.target_kw),
            is_active=True,
            inactive_reason="",
            effective_weight=float(frame.cargo_tons),
        )

    def validate_and_tag(
        self,
        frames: Iterable[RawHoldTelemetry | dict],
        policy: VoyageWindowPolicy | None = None,
        canonical_order: bool = True,
    ) -> tuple[list[TaggedHoldRecord], IngestBatchSummary]:
        """Validate frames, enforce voyage window boundaries, deduplicate, and tag bays."""
        active_policy = policy or self._default_policy
        if (
            active_policy.window_start_sec is not None
            and active_policy.window_end_sec is not None
            and active_policy.window_start_sec > active_policy.window_end_sec
        ):
            raise IngestValidationError("window_start_sec cannot exceed window_end_sec")

        seen: dict[tuple[str, str, str, int], TaggedHoldRecord] = {}
        total_received = 0
        dropped_future = 0
        dropped_pre_window = 0
        deduplicated_exact = 0
        inactive_reasons: dict[str, int] = defaultdict(int)
        voyage_set: set[str] = set()

        for item in frames:
            total_received += 1
            frame = item if isinstance(item, RawHoldTelemetry) else RawHoldTelemetry.from_dict(item)
            self._validate_identifiers(frame)

            if (
                active_policy.window_start_sec is not None
                and frame.epoch_sec < active_policy.window_start_sec
            ):
                dropped_pre_window += 1
                continue
            if (
                active_policy.window_end_sec is not None
                and frame.epoch_sec > active_policy.window_end_sec
            ):
                if active_policy.reject_future:
                    raise FutureWindowLeakError(
                        f"telemetry epoch {frame.epoch_sec} exceeds horizon "
                        f"{active_policy.window_end_sec} for {frame.voyage_id}/{frame.vessel_id}"
                    )
                dropped_future += 1
                continue

            tagged = self._to_tagged_record(frame, active_policy)
            key = tagged.canonical_key()
            existing = seen.get(key)
            if existing is not None:
                if existing.signature() != tagged.signature():
                    raise DuplicateSlotConflictError(
                        f"conflicting telemetry for canonical slot {key}"
                    )
                deduplicated_exact += 1
                continue

            seen[key] = tagged
            voyage_set.add(tagged.voyage_id)
            if not tagged.is_active:
                inactive_reasons[tagged.inactive_reason] += 1

        records = list(seen.values())
        if canonical_order:
            records.sort(key=lambda rec: rec.canonical_key())

        accepted_active = sum(1 for rec in records if rec.is_active)
        tagged_inactive = len(records) - accepted_active
        summary = IngestBatchSummary(
            voyage_ids=tuple(sorted(voyage_set)),
            total_received=total_received,
            accepted_active=accepted_active,
            tagged_inactive=tagged_inactive,
            dropped_future=dropped_future,
            dropped_pre_window=dropped_pre_window,
            deduplicated_exact=deduplicated_exact,
            inactive_reasons=dict(sorted(inactive_reasons.items())),
        )
        return records, summary

    @staticmethod
    def partition_by_voyage(
        records: Sequence[TaggedHoldRecord],
    ) -> dict[str, list[TaggedHoldRecord]]:
        """Group tagged records by voyage_id in deterministic canonical order."""
        grouped: dict[str, list[TaggedHoldRecord]] = defaultdict(list)
        for rec in records:
            grouped[rec.voyage_id].append(rec)
        return {vid: sorted(items, key=lambda r: r.canonical_key()) for vid, items in sorted(grouped.items())}

    @staticmethod
    def slice_micro_batches(
        records: Sequence[TaggedHoldRecord], batch_size: int
    ) -> list[list[TaggedHoldRecord]]:
        """Split a record sequence into fixed-size micro-batches."""
        if batch_size <= 0:
            raise IngestValidationError(f"batch_size must be > 0, got {batch_size}")
        return [list(records[idx : idx + batch_size]) for idx in range(0, len(records), batch_size)]
