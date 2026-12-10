"""Contracts for deterministic fleet-wide load feature folding and shard equivalence."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


class ShardVersionMismatchError(ValueError):
    """Raised when merging load shards produced under different calibration versions."""


@dataclass(frozen=True)
class LoadAccumulatorShard:
    """Associative sufficient-statistics shard for weighted thermal load regression."""

    rule_version: str
    active_count: int
    masked_count: int
    total_weight: Decimal
    weighted_feat_sum: tuple[Decimal, Decimal, Decimal, Decimal]
    weighted_target_sum: Decimal
    cross_xx: tuple[
        tuple[Decimal, Decimal, Decimal, Decimal],
        tuple[Decimal, Decimal, Decimal, Decimal],
        tuple[Decimal, Decimal, Decimal, Decimal],
        tuple[Decimal, Decimal, Decimal, Decimal],
    ]
    cross_xy: tuple[Decimal, Decimal, Decimal, Decimal]
    target_sq_sum: Decimal
    canonical_keys: tuple[tuple[str, str, str, int], ...]
    shard_digest: str

    def to_summary_dict(self) -> dict[str, object]:
        """Serialize shard metadata and floating-point totals for inspection."""
        return {
            "rule_version": self.rule_version,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "total_weight": float(self.total_weight),
            "weighted_target_sum": float(self.weighted_target_sum),
            "shard_digest": self.shard_digest,
        }


@dataclass(frozen=True)
class ReducedGradientBatch:
    """Deterministic regression gradient and loss summary derived from reduced shards."""

    rule_version: str
    active_count: int
    masked_count: int
    total_weight: float
    grad_weights: tuple[float, float, float, float]
    grad_bias: float
    weighted_mse: float
    shard_digest: str
