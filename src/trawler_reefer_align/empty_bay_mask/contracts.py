"""Contracts for empty-bay zero-contribution masking and stabilized thermal rescaling."""

from __future__ import annotations

from dataclasses import dataclass


FEATURE_COUNT = 4


@dataclass(frozen=True)
class CalibrationProfile:
    """Active fleet calibration parameters propagated from the ledger."""

    version_id: str = "cal-v1"
    brine_offset_c: float = -60.0
    compressor_gain: float = 1.0
    ambient_coeff: float = 0.35

    def __post_init__(self) -> None:
        if self.compressor_gain <= 0.0:
            raise ValueError(f"compressor_gain must be > 0, got {self.compressor_gain}")


@dataclass(frozen=True)
class BayMaskConfig:
    """Numerical safety thresholds for variance clamping and extreme-scale rescaling."""

    std_floor: float = 1e-9
    scale_pivot_threshold: float = 1e12


@dataclass(frozen=True)
class MaskedHoldSample:
    """Normalized feature sample with explicit zero-contribution mask for inactive bays."""

    canonical_key: tuple[str, str, str, int]
    voyage_id: str
    vessel_id: str
    hold_slot: str
    seq_no: int
    epoch_sec: int
    rule_version: str
    is_active: bool
    mask_value: float
    weight: float
    features: tuple[float, float, float, float]
    target_kw: float
    defrost_delta_c: float


@dataclass(frozen=True)
class ThermalFeatureStats:
    """Weighted centered moments computed strictly across active, unmasked bays."""

    rule_version: str
    active_count: int
    masked_count: int
    total_weight: float
    means: tuple[float, float, float, float]
    variances: tuple[float, float, float, float]
    scales: tuple[float, float, float, float]
    zero_variance_flags: tuple[bool, bool, bool, bool]
