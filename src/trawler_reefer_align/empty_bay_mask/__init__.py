"""Public facade for empty-bay masking, thermal rescaling, and variance safety."""

from .contracts import (
    FEATURE_COUNT,
    BayMaskConfig,
    CalibrationProfile,
    MaskedHoldSample,
    ThermalFeatureStats,
)
from .service import EmptyBayMasker, scaled_l2_norm

__all__ = [
    "FEATURE_COUNT",
    "BayMaskConfig",
    "CalibrationProfile",
    "EmptyBayMasker",
    "MaskedHoldSample",
    "ThermalFeatureStats",
    "scaled_l2_norm",
]
