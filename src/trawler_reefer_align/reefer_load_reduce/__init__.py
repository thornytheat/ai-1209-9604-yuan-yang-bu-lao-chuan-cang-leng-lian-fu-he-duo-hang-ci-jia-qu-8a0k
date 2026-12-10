"""Public facade for deterministic fleet load feature folding and shard reduction."""

from .contracts import (
    LoadAccumulatorShard,
    ReducedGradientBatch,
    ShardVersionMismatchError,
)
from .service import ReeferLoadReducer

__all__ = [
    "LoadAccumulatorShard",
    "ReducedGradientBatch",
    "ReeferLoadReducer",
    "ShardVersionMismatchError",
]
