"""Compressor duty gradient accumulation, norm clamping, and decay schedule service."""

from __future__ import annotations

import math
from typing import Sequence

from trawler_reefer_align.reefer_load_reduce.contracts import ReducedGradientBatch

from .contracts import (
    CompressorModelState,
    ModelVersionConflictError,
    OptimizerScheduleConfig,
    StepAuditReport,
)


def _safe_euclid_norm(components: Sequence[float]) -> float:
    """Compute overflow-safe L2 norm using max-abs rescaling."""
    if not components:
        return 0.0
    peak = max(abs(val) for val in components)
    if peak == 0.0:
        return 0.0
    if not math.isfinite(peak):
        return float("inf")
    sum_sq = sum((val / peak) ** 2 for val in components)
    return peak * math.sqrt(sum_sq)


class CompressorDecayStepper:
    """Updates compressor power regression parameters with norm clamping and LR decay."""

    def __init__(self, config: OptimizerScheduleConfig | None = None) -> None:
        self._config = config or OptimizerScheduleConfig()

    @property
    def config(self) -> OptimizerScheduleConfig:
        """Return active optimizer schedule parameters."""
        return self._config

    @staticmethod
    def initial_state(rule_version: str) -> CompressorModelState:
        """Create a clean zero-initialized model checkpoint bound to a rule version."""
        return CompressorModelState(
            rule_version=rule_version,
            step_index=0,
            weights=(0.0, 0.0, 0.0, 0.0),
            bias=0.0,
            last_loss=0.0,
            last_grad_norm=0.0,
            was_clipped=False,
            effective_lr=0.0,
        )

    def compute_lr(self, step_index: int) -> float:
        """Evaluate inverse-linear step learning rate schedule with lower floor."""
        if step_index < 0:
            raise ValueError(f"step_index must be >= 0, got {step_index}")
        decayed = self._config.base_lr / (1.0 + self._config.decay_rate * step_index)
        return max(self._config.min_lr, decayed)

    def regularize_and_clip(
        self,
        grad_weights: tuple[float, float, float, float],
        grad_bias: float,
        current_weights: tuple[float, float, float, float],
    ) -> tuple[tuple[float, float, float, float], float, float, float, bool]:
        """Add L2 weight decay to gradients and clamp global L2 norm."""
        reg_w = tuple(
            grad_weights[idx] + self._config.l2_penalty * current_weights[idx]
            for idx in range(4)
        )
        reg_tuple = (reg_w[0], reg_w[1], reg_w[2], reg_w[3])
        all_components = (reg_tuple[0], reg_tuple[1], reg_tuple[2], reg_tuple[3], grad_bias)
        raw_norm = _safe_euclid_norm(all_components)
        if not math.isfinite(raw_norm):
            raise ValueError("non-finite gradient norm encountered before clipping")

        cap = self._config.max_grad_norm
        if raw_norm > cap and raw_norm > 0.0:
            scale = cap / raw_norm
            clipped_w = (
                reg_tuple[0] * scale,
                reg_tuple[1] * scale,
                reg_tuple[2] * scale,
                reg_tuple[3] * scale,
            )
            clipped_b = grad_bias * scale
            return clipped_w, clipped_b, raw_norm, cap, True

        return reg_tuple, grad_bias, raw_norm, raw_norm, False

    def apply_gradient_step(
        self,
        state: CompressorModelState,
        grad_batch: ReducedGradientBatch,
    ) -> StepAuditReport:
        """Apply one deterministic gradient step from a reduced shard batch."""
        if grad_batch.rule_version != state.rule_version:
            raise ModelVersionConflictError(
                f"gradient batch rule_version {grad_batch.rule_version!r} does not match "
                f"checkpoint rule_version {state.rule_version!r}"
            )

        if grad_batch.active_count <= 0 or grad_batch.total_weight <= 0.0:
            return StepAuditReport(
                prev_step=state.step_index,
                next_step=state.step_index,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                effective_lr=0.0,
                weighted_mse=0.0,
                state=state,
            )

        lr = self.compute_lr(state.step_index)
        clipped_w, clipped_b, raw_norm, clipped_norm, was_clipped = self.regularize_and_clip(
            grad_batch.grad_weights,
            grad_batch.grad_bias,
            state.weights,
        )

        next_w = (
            state.weights[0] - lr * clipped_w[0],
            state.weights[1] - lr * clipped_w[1],
            state.weights[2] - lr * clipped_w[2],
            state.weights[3] - lr * clipped_w[3],
        )
        next_b = state.bias - lr * clipped_b
        next_state = CompressorModelState(
            rule_version=state.rule_version,
            step_index=state.step_index + 1,
            weights=next_w,
            bias=next_b,
            last_loss=grad_batch.weighted_mse,
            last_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            effective_lr=lr,
        )
        return StepAuditReport(
            prev_step=state.step_index,
            next_step=next_state.step_index,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            effective_lr=lr,
            weighted_mse=grad_batch.weighted_mse,
            state=next_state,
        )

    @staticmethod
    def predict_kw(
        state: CompressorModelState,
        features: tuple[float, float, float, float],
    ) -> float:
        """Predict scaled compressor load (kW) from standardized thermal features."""
        return (
            state.weights[0] * features[0]
            + state.weights[1] * features[1]
            + state.weights[2] * features[2]
            + state.weights[3] * features[3]
            + state.bias
        )
