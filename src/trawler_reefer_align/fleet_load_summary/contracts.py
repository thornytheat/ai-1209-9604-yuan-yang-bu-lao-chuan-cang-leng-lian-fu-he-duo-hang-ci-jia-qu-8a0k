"""Contracts for auditable fleet load summarization, anomaly boundaries, and ledger reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class ResourceBudgetExceededError(RuntimeError):
    """Raised when summary protection time or peak memory breaks the configured production ceiling."""


VERDICT_NORMAL = "NORMAL"
VERDICT_WARMUP_GRACE = "WARMUP_GRACE"
VERDICT_QUARANTINED = "QUARANTINED"
VERDICT_INACTIVE = "INACTIVE"

SUMMARY_VERDICTS = frozenset(
    {VERDICT_NORMAL, VERDICT_WARMUP_GRACE, VERDICT_QUARANTINED, VERDICT_INACTIVE}
)

# Robust-z breach reason suffixes per inspected physical channel.
CHANNEL_TARGET_KW = "TARGET_KW"
CHANNEL_BRINE_TEMP = "BRINE_TEMP"
CHANNEL_CARGO_TONS = "CARGO_TONS"
DEFROST_SURGE_REASON = "DEFROST_SURGE"


@dataclass(frozen=True)
class SummaryBoundaryConfig:
    """Data-derived robust boundary, warmup grace window, and resource ceiling configuration."""

    strict_z: float = 3.5
    grace_z: float = 6.0
    warmup_statuses: tuple[str, ...] = ("CHILL",)
    warmup_max_active_rank: int = 2
    min_voyage_sample_size: int = 5
    mad_floor: float = 1e-9
    mad_consistency: float = 1.4826
    defrost_delta_threshold: float = 12.0
    time_budget_ms: float = 400.0
    memory_budget_kib: float = 8192.0
    weight_rel_tolerance: float = 1e-9

    def __post_init__(self) -> None:
        if not (0.0 < self.strict_z < self.grace_z):
            raise ValueError("require 0 < strict_z < grace_z")
        if self.warmup_max_active_rank < 1:
            raise ValueError("warmup_max_active_rank must be >= 1")
        if self.min_voyage_sample_size < 2:
            raise ValueError("min_voyage_sample_size must be >= 2")
        if self.mad_floor <= 0.0:
            raise ValueError("mad_floor must be > 0")
        if self.mad_consistency <= 0.0:
            raise ValueError("mad_consistency must be > 0")
        if self.defrost_delta_threshold < 0.0:
            raise ValueError("defrost_delta_threshold must be >= 0")
        if self.time_budget_ms <= 0.0 or self.memory_budget_kib <= 0.0:
            raise ValueError("resource budgets must be > 0")
        if self.weight_rel_tolerance <= 0.0:
            raise ValueError("weight_rel_tolerance must be > 0")

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "SummaryBoundaryConfig":
        """Build config from config/defaults.json section, applying validated overrides."""
        if not payload:
            return cls()
        warmup = payload.get("warmup_statuses", ("CHILL",))
        if isinstance(warmup, str):
            warmup = (warmup,)
        return cls(
            strict_z=float(payload.get("strict_z", 3.5)),
            grace_z=float(payload.get("grace_z", 6.0)),
            warmup_statuses=tuple(str(v) for v in warmup),
            warmup_max_active_rank=int(payload.get("warmup_max_active_rank", 2)),
            min_voyage_sample_size=int(payload.get("min_voyage_sample_size", 5)),
            mad_floor=float(payload.get("mad_floor", 1e-9)),
            mad_consistency=float(payload.get("mad_consistency", 1.4826)),
            defrost_delta_threshold=float(payload.get("defrost_delta_threshold", 12.0)),
            time_budget_ms=float(payload.get("time_budget_ms", 400.0)),
            memory_budget_kib=float(payload.get("memory_budget_kib", 8192.0)),
            weight_rel_tolerance=float(payload.get("weight_rel_tolerance", 1e-9)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize boundary and budget configuration for audit output."""
        return {
            "strict_z": self.strict_z,
            "grace_z": self.grace_z,
            "warmup_statuses": list(self.warmup_statuses),
            "warmup_max_active_rank": self.warmup_max_active_rank,
            "min_voyage_sample_size": self.min_voyage_sample_size,
            "mad_floor": self.mad_floor,
            "mad_consistency": self.mad_consistency,
            "defrost_delta_threshold": self.defrost_delta_threshold,
            "time_budget_ms": self.time_budget_ms,
            "memory_budget_kib": self.memory_budget_kib,
            "weight_rel_tolerance": self.weight_rel_tolerance,
        }


@dataclass(frozen=True)
class RobustBoundary:
    """Median/MAD boundary derived strictly from active holds of one voyage or the fleet."""

    scope: str
    sample_size: int
    source: str  # "VOYAGE" or "FLEET_FALLBACK"
    median: float
    mad: float
    scale: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "sample_size": self.sample_size,
            "source": self.source,
            "median": round(self.median, 9),
            "mad": round(self.mad, 9),
            "scale": None if self.scale is None else round(self.scale, 9),
        }


@dataclass(frozen=True)
class HoldVerdict:
    """Per-hold reviewable classification with full boundary evidence and zero-weight mask."""

    canonical_key: tuple[str, str, str, int]
    voyage_id: str
    vessel_id: str
    hold_slot: str
    seq_no: int
    epoch_sec: int
    hold_status: str
    verdict: str
    is_active: bool
    weight: float
    target_kw: float
    attenuation_factor: float
    warmup_eligible: bool
    warmup_rank: int
    robust_z: dict[str, float]
    breach_reasons: tuple[str, ...]
    inactive_reason: str
    boundary_source: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_key": list(self.canonical_key),
            "voyage_id": self.voyage_id,
            "vessel_id": self.vessel_id,
            "hold_slot": self.hold_slot,
            "seq_no": self.seq_no,
            "epoch_sec": self.epoch_sec,
            "hold_status": self.hold_status,
            "verdict": self.verdict,
            "is_active": self.is_active,
            "weight": round(self.weight, 9),
            "target_kw": round(self.target_kw, 9),
            "attenuation_factor": round(self.attenuation_factor, 9),
            "warmup_eligible": self.warmup_eligible,
            "warmup_rank": self.warmup_rank,
            "robust_z": {name: round(val, 6) for name, val in sorted(self.robust_z.items())},
            "breach_reasons": list(self.breach_reasons),
            "inactive_reason": self.inactive_reason,
            "boundary_source": self.boundary_source,
            "evidence": dict(self.evidence),
        }


@dataclass(frozen=True)
class LoadRollup:
    """Weight and target-load aggregate for a fleet, voyage, or vessel scope."""

    scope: str
    active_count: int
    inactive_count: int
    normal_count: int
    warmup_grace_count: int
    quarantined_count: int
    gross_cargo_tons: float
    baseline_cargo_tons: float
    warmup_cargo_tons: float
    quarantined_cargo_tons: float
    baseline_sample_count: int
    baseline_mean_target_kw: float
    baseline_pstdev_target_kw: float
    baseline_min_target_kw: float
    baseline_max_target_kw: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "active_count": self.active_count,
            "inactive_count": self.inactive_count,
            "normal_count": self.normal_count,
            "warmup_grace_count": self.warmup_grace_count,
            "quarantined_count": self.quarantined_count,
            "gross_cargo_tons": round(self.gross_cargo_tons, 9),
            "baseline_cargo_tons": round(self.baseline_cargo_tons, 9),
            "warmup_cargo_tons": round(self.warmup_cargo_tons, 9),
            "quarantined_cargo_tons": round(self.quarantined_cargo_tons, 9),
            "baseline_sample_count": self.baseline_sample_count,
            "baseline_mean_target_kw": round(self.baseline_mean_target_kw, 9),
            "baseline_pstdev_target_kw": round(self.baseline_pstdev_target_kw, 9),
            "baseline_min_target_kw": round(self.baseline_min_target_kw, 9),
            "baseline_max_target_kw": round(self.baseline_max_target_kw, 9),
        }


@dataclass(frozen=True)
class ReplayedCommitArtifact:
    """Per-commit replay inputs and recomputed shard used for ledger reconciliation."""

    commit_id: int
    idempotency_key: str
    voyage_id: str
    rule_version: str
    stored_shard_digest: str
    stored_active_count: int
    stored_masked_count: int
    stored_total_weight: float
    recomputed_shard_digest: str
    recomputed_active_count: int
    recomputed_masked_count: int
    recomputed_total_weight: float


@dataclass(frozen=True)
class LedgerReconciliation:
    """Audit result comparing the live summary replay against the SQLite WAL ledger."""

    rule_version: str
    lock_rev: int
    ledger_commit_count: int
    replayed_commit_count: int
    ledger_commit_ids: tuple[int, ...]
    ledger_voyage_ids: tuple[str, ...]
    replayed_voyage_ids: tuple[str, ...]
    ledger_active_count: int
    replayed_active_count: int
    ledger_masked_count: int
    replayed_masked_count: int
    ledger_total_weight: float
    replayed_effective_weight: float
    gross_cargo_weight: float
    weight_abs_diff: float
    weight_rel_diff: float
    per_commit_digest_match: bool
    reconciled: bool
    mismatches: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "lock_rev": self.lock_rev,
            "ledger_commit_count": self.ledger_commit_count,
            "replayed_commit_count": self.replayed_commit_count,
            "ledger_commit_ids": list(self.ledger_commit_ids),
            "ledger_voyage_ids": list(self.ledger_voyage_ids),
            "replayed_voyage_ids": list(self.replayed_voyage_ids),
            "ledger_active_count": self.ledger_active_count,
            "replayed_active_count": self.replayed_active_count,
            "ledger_masked_count": self.ledger_masked_count,
            "replayed_masked_count": self.replayed_masked_count,
            "ledger_total_weight": round(self.ledger_total_weight, 9),
            "replayed_effective_weight": round(self.replayed_effective_weight, 9),
            "gross_cargo_weight": round(self.gross_cargo_weight, 9),
            "weight_abs_diff": round(self.weight_abs_diff, 12),
            "weight_rel_diff": round(self.weight_rel_diff, 12),
            "per_commit_digest_match": self.per_commit_digest_match,
            "reconciled": self.reconciled,
            "mismatches": list(self.mismatches),
        }


@dataclass(frozen=True)
class ResourceUsage:
    """Measured protection cost of one summary build."""

    elapsed_ms: float
    peak_memory_kib: float
    time_budget_ms: float
    memory_budget_kib: float
    within_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "elapsed_ms": round(self.elapsed_ms, 3),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "time_budget_ms": self.time_budget_ms,
            "memory_budget_kib": self.memory_budget_kib,
            "within_budget": self.within_budget,
        }


@dataclass(frozen=True)
class FleetLoadSummary:
    """Deterministic, reviewable fleet load summary tied to one active calibration version."""

    rule_version: str
    lock_rev: int
    generated_at_epoch: int
    boundary_config: dict[str, Any]
    boundaries: dict[str, dict[str, dict[str, Any]]]
    fleet_rollup: LoadRollup
    voyage_rollups: dict[str, LoadRollup]
    vessel_rollups: dict[str, LoadRollup]
    verdicts: tuple[HoldVerdict, ...]
    reconciliation: LedgerReconciliation
    resource_usage: ResourceUsage
    summary_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "lock_rev": self.lock_rev,
            "generated_at_epoch": self.generated_at_epoch,
            "boundary_config": self.boundary_config,
            "boundaries": {
                scope: {channel: boundary.to_dict() for channel, boundary in sorted(channels.items())}
                for scope, channels in sorted(self.boundaries.items())
            },
            "fleet_rollup": self.fleet_rollup.to_dict(),
            "voyage_rollups": {scope: rollup.to_dict() for scope, rollup in sorted(self.voyage_rollups.items())},
            "vessel_rollups": {scope: rollup.to_dict() for scope, rollup in sorted(self.vessel_rollups.items())},
            "verdicts": [verdict.to_dict() for verdict in self.verdicts],
            "quarantined_holds": [v.to_dict() for v in self.verdicts if v.verdict == VERDICT_QUARANTINED],
            "warmup_grace_holds": [v.to_dict() for v in self.verdicts if v.verdict == VERDICT_WARMUP_GRACE],
            "reconciliation": self.reconciliation.to_dict(),
            "resource_usage": self.resource_usage.to_dict(),
            "summary_digest": self.summary_digest,
        }
