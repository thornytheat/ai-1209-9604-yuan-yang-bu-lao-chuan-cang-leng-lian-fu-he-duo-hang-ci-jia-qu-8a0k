"""Contracts for SQLite WAL calibration ledger, idempotent commit, and rollback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class LedgerError(RuntimeError):
    """Base error for calibration ledger persistence failures."""


class OptimisticLockConflictError(LedgerError):
    """Raised when expected_lock_rev fails BEGIN IMMEDIATE concurrency verification."""


class UnknownVersionError(LedgerError):
    """Raised when referencing a calibration version absent from the ledger."""


class VoyageNotFoundError(LedgerError):
    """Raised when retracting a voyage with no active commits."""


@dataclass(frozen=True)
class CalibrationVersionRecord:
    """Persisted fleet calibration rule parameters and optimistic lock state."""

    version_id: str
    seq_order: int
    parent_version: str | None
    brine_offset_c: float
    compressor_gain: float
    ambient_coeff: float
    lock_rev: int
    is_active: bool
    created_at_epoch: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize version record to JSON-compatible mapping."""
        return {
            "version_id": self.version_id,
            "seq_order": self.seq_order,
            "parent_version": self.parent_version,
            "brine_offset_c": self.brine_offset_c,
            "compressor_gain": self.compressor_gain,
            "ambient_coeff": self.ambient_coeff,
            "lock_rev": self.lock_rev,
            "is_active": self.is_active,
            "created_at_epoch": self.created_at_epoch,
        }


@dataclass(frozen=True)
class VoyageCommitRecord:
    """Persisted voyage shard commit entry stored in the SQLite WAL ledger."""

    commit_id: int
    idempotency_key: str
    voyage_id: str
    rule_version: str
    shard_digest: str
    active_count: int
    masked_count: int
    total_weight: float
    records_payload: tuple[dict[str, Any], ...]
    model_state_dict: dict[str, Any]
    status: str
    created_at_epoch: int


@dataclass(frozen=True)
class CommitReceipt:
    """Result of an idempotent voyage commit operation."""

    commit_id: int
    idempotency_key: str
    voyage_id: str
    rule_version: str
    lock_rev: int
    deduplicated: bool
    shard_digest: str


@dataclass(frozen=True)
class RollbackResult:
    """Summary returned when rolling back calibration rule version."""

    target_version: CalibrationVersionRecord
    invalidated_versions: tuple[str, ...]
    rolled_back_voyages: tuple[str, ...]
    retained_active_commits: int
