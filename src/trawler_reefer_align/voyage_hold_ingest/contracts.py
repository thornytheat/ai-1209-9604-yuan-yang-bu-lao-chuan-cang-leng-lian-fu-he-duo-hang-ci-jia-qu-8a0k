"""Contracts for voyage hold telemetry intake, window cutting, and empty-bay tagging."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


INACTIVE_HOLD_STATUSES = frozenset({"EMPTY", "PORT_STANDBY"})
VALID_HOLD_STATUSES = frozenset({"LADEN", "CHILL", "DEFROST", "EMPTY", "PORT_STANDBY"})
DEFAULT_MISSING_SENTINELS: tuple[float, ...] = (-999.0, -9999.0, -32768.0)


class IngestValidationError(ValueError):
    """Raised when incoming trawler hold telemetry violates schema or bounds."""


class FutureWindowLeakError(IngestValidationError):
    """Raised when telemetry epoch exceeds the active voyage evaluation horizon."""


class DuplicateSlotConflictError(IngestValidationError):
    """Raised when duplicate canonical slot keys carry divergent payloads."""


@dataclass(frozen=True)
class VoyageWindowPolicy:
    """Temporal boundary and sentinel tagging configuration for telemetry intake."""

    window_start_sec: int | None = None
    window_end_sec: int | None = None
    reject_future: bool = True
    missing_sentinels: tuple[float, ...] = DEFAULT_MISSING_SENTINELS
    min_hold_temp_c: float = -85.0
    max_hold_temp_c: float = 45.0
    max_scale_magnitude: float = 1e180


@dataclass(frozen=True)
class RawHoldTelemetry:
    """Raw hold telemetry frame transmitted from an offshore trawler."""

    voyage_id: str
    vessel_id: str
    hold_slot: str
    seq_no: int
    epoch_sec: int
    hold_status: str
    cargo_tons: float
    brine_temp_c: float
    ambient_sea_c: float
    compressor_duty: float
    defrost_delta_c: float
    target_kw: float
    is_padding: bool = False

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RawHoldTelemetry":
        """Construct a telemetry frame from an untrusted dictionary payload."""
        required = (
            "voyage_id",
            "vessel_id",
            "hold_slot",
            "seq_no",
            "epoch_sec",
            "hold_status",
            "cargo_tons",
            "brine_temp_c",
            "ambient_sea_c",
            "compressor_duty",
            "defrost_delta_c",
            "target_kw",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise IngestValidationError(f"missing required telemetry fields: {', '.join(missing)}")
        try:
            return cls(
                voyage_id=str(payload["voyage_id"]),
                vessel_id=str(payload["vessel_id"]),
                hold_slot=str(payload["hold_slot"]),
                seq_no=int(payload["seq_no"]),
                epoch_sec=int(payload["epoch_sec"]),
                hold_status=str(payload["hold_status"]).upper(),
                cargo_tons=float(payload["cargo_tons"]),
                brine_temp_c=float(payload["brine_temp_c"]),
                ambient_sea_c=float(payload["ambient_sea_c"]),
                compressor_duty=float(payload["compressor_duty"]),
                defrost_delta_c=float(payload["defrost_delta_c"]),
                target_kw=float(payload["target_kw"]),
                is_padding=bool(payload.get("is_padding", False)),
            )
        except (TypeError, ValueError) as exc:
            raise IngestValidationError(f"malformed numeric or integer field: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        """Serialize telemetry frame to a JSON-compatible dictionary."""
        return {
            "voyage_id": self.voyage_id,
            "vessel_id": self.vessel_id,
            "hold_slot": self.hold_slot,
            "seq_no": self.seq_no,
            "epoch_sec": self.epoch_sec,
            "hold_status": self.hold_status,
            "cargo_tons": self.cargo_tons,
            "brine_temp_c": self.brine_temp_c,
            "ambient_sea_c": self.ambient_sea_c,
            "compressor_duty": self.compressor_duty,
            "defrost_delta_c": self.defrost_delta_c,
            "target_kw": self.target_kw,
            "is_padding": self.is_padding,
        }


@dataclass(frozen=True)
class TaggedHoldRecord:
    """Validated hold telemetry record with canonical key and active-bay mask status."""

    voyage_id: str
    vessel_id: str
    hold_slot: str
    seq_no: int
    epoch_sec: int
    hold_status: str
    cargo_tons: float
    brine_temp_c: float
    ambient_sea_c: float
    compressor_duty: float
    defrost_delta_c: float
    target_kw: float
    is_active: bool
    inactive_reason: str
    effective_weight: float

    def canonical_key(self) -> tuple[str, str, str, int]:
        """Return deterministic canonical ordering key across vessels and voyages."""
        return (self.voyage_id, self.vessel_id, self.hold_slot, self.seq_no)

    def signature(self) -> tuple[Any, ...]:
        """Return immutable structural signature for duplicate conflict checking."""
        return (
            self.epoch_sec,
            self.hold_status,
            self.cargo_tons,
            self.brine_temp_c,
            self.ambient_sea_c,
            self.compressor_duty,
            self.defrost_delta_c,
            self.target_kw,
            self.is_active,
            self.inactive_reason,
        )


@dataclass(frozen=True)
class IngestBatchSummary:
    """Aggregate audit summary produced during hold telemetry intake."""

    voyage_ids: tuple[str, ...]
    total_received: int
    accepted_active: int
    tagged_inactive: int
    dropped_future: int
    dropped_pre_window: int
    deduplicated_exact: int
    inactive_reasons: dict[str, int] = field(default_factory=dict)
