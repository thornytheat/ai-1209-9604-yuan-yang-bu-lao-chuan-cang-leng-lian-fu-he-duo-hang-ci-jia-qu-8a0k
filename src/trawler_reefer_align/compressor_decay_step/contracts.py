"""Contracts for compressor duty regression gradient clamping and decay schedule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ModelVersionConflictError(ValueError):
    """Raised when applying a gradient batch from a mismatched calibration rule version."""


@dataclass(frozen=True)
class OptimizerScheduleConfig:
    """Hyperparameters governing gradient clamping, L2 regularization, and LR decay."""

    base_lr: float = 0.05
    decay_rate: float = 0.08
    l2_penalty: float = 0.001
    max_grad_norm: float = 4.0
    min_lr: float = 1e-4

    def __post_init__(self) -> None:
        if self.base_lr <= 0.0:
            raise ValueError(f"base_lr must be > 0, got {self.base_lr}")
        if self.decay_rate < 0.0:
            raise ValueError(f"decay_rate must be >= 0, got {self.decay_rate}")
        if self.l2_penalty < 0.0:
            raise ValueError(f"l2_penalty must be >= 0, got {self.l2_penalty}")
        if self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0, got {self.max_grad_norm}")


@dataclass(frozen=True)
class CompressorModelState:
    """Immutable regression checkpoint for pelagic fleet compressor power prediction."""

    rule_version: str
    step_index: int
    weights: tuple[float, float, float, float]
    bias: float
    last_loss: float = 0.0
    last_grad_norm: float = 0.0
    was_clipped: bool = False
    effective_lr: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize checkpoint state to a JSON-compatible mapping."""
        return {
            "rule_version": self.rule_version,
            "step_index": self.step_index,
            "weights": list(self.weights),
            "bias": self.bias,
            "last_loss": self.last_loss,
            "last_grad_norm": self.last_grad_norm,
            "was_clipped": self.was_clipped,
            "effective_lr": self.effective_lr,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CompressorModelState":
        """Reconstruct a model checkpoint from persisted JSON metadata."""
        raw_w = payload["weights"]
        if len(raw_w) != 4:
            raise ValueError(f"expected 4 weights, got {len(raw_w)}")
        return cls(
            rule_version=str(payload["rule_version"]),
            step_index=int(payload["step_index"]),
            weights=(float(raw_w[0]), float(raw_w[1]), float(raw_w[2]), float(raw_w[3])),
            bias=float(payload["bias"]),
            last_loss=float(payload.get("last_loss", 0.0)),
            last_grad_norm=float(payload.get("last_grad_norm", 0.0)),
            was_clipped=bool(payload.get("was_clipped", False)),
            effective_lr=float(payload.get("effective_lr", 0.0)),
        )


@dataclass(frozen=True)
class StepAuditReport:
    """Audit details emitted by a single compressor regression update step."""

    prev_step: int
    next_step: int
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    effective_lr: float
    weighted_mse: float
    state: CompressorModelState
