"""Contracts for defrost surge gating, anomalous hold attenuation, and version isolation."""

from __future__ import annotations

from dataclasses import dataclass, field


class FenceVersionMismatchError(ValueError):
    """Raised when samples from a stale or rolled-back rule version cross the fence."""


class FenceHorizonLeakError(ValueError):
    """Raised when a sample epoch violates the fence calibration horizon."""


@dataclass(frozen=True)
class SpikeFenceConfig:
    """Thresholds controlling defrost surge detection and Huber residual attenuation."""

    defrost_delta_threshold: float = 12.0
    surge_huber_delta: float = 3.5
    attenuation_factor: float = 0.25
    max_horizon_epoch: int | None = None

    def __post_init__(self) -> None:
        if self.defrost_delta_threshold < 0.0:
            raise ValueError("defrost_delta_threshold must be >= 0")
        if self.surge_huber_delta <= 0.0:
            raise ValueError("surge_huber_delta must be > 0")
        if not (0.0 < self.attenuation_factor <= 1.0):
            raise ValueError("attenuation_factor must lie in (0, 1]")


@dataclass(frozen=True)
class FenceEvaluationResult:
    """Output of spike-fence inspection containing per-key attenuation multipliers."""

    rule_version: str
    active_evaluated: int
    surge_flagged_count: int
    attenuation_map: dict[tuple[str, str, str, int], float] = field(default_factory=dict)
    flagged_reasons: dict[tuple[str, str, str, int], str] = field(default_factory=dict)


@dataclass(frozen=True)
class FenceBufferSnapshot:
    """Version-scoped audit snapshot of attenuated holds retained by the fence."""

    active_version: str
    tracked_versions: tuple[str, ...]
    voyage_surge_counts: dict[str, int]
    total_attenuated: int
