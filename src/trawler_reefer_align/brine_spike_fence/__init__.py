"""Public facade for defrost surge gate, hold attenuation, and calibration version fence."""

from .contracts import (
    FenceBufferSnapshot,
    FenceEvaluationResult,
    FenceHorizonLeakError,
    FenceVersionMismatchError,
    SpikeFenceConfig,
)
from .service import BrineSpikeFence

__all__ = [
    "BrineSpikeFence",
    "FenceBufferSnapshot",
    "FenceEvaluationResult",
    "FenceHorizonLeakError",
    "FenceVersionMismatchError",
    "SpikeFenceConfig",
]
