"""Contracts for multi-mode equivalence reconciliation and memory/throughput benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParityVerificationReport:
    """Numerical equivalence audit across single, micro-batch, full, and shuffled shards."""

    passed: bool
    active_count: int
    masked_count: int
    max_weight_diff: float
    max_grad_diff: float
    max_loss_diff: float
    empty_mask_diff: float
    digests_match: bool
    mode_digests: dict[str, str]
    final_weights: tuple[float, float, float, float]
    final_bias: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize parity report to JSON-compatible mapping."""
        return {
            "passed": self.passed,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "max_weight_diff": self.max_weight_diff,
            "max_grad_diff": self.max_grad_diff,
            "max_loss_diff": self.max_loss_diff,
            "empty_mask_diff": self.empty_mask_diff,
            "digests_match": self.digests_match,
            "mode_digests": dict(self.mode_digests),
            "final_weights": list(self.final_weights),
            "final_bias": self.final_bias,
        }


@dataclass(frozen=True)
class BenchRunReport:
    """Throughput, peak memory, and parity report from streaming bench execution."""

    item_count: int
    active_count: int
    masked_count: int
    elapsed_ms: float
    items_per_sec: float
    peak_memory_kib: float
    parity: ParityVerificationReport

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark output to JSON-compatible mapping."""
        return {
            "item_count": self.item_count,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "items_per_sec": round(self.items_per_sec, 1),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "parity": self.parity.to_dict(),
        }
