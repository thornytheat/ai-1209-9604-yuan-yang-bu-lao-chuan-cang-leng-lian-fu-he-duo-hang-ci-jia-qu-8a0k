"""Unit tests for compressor gradient norm clamping and step decay schedule."""

import unittest

from trawler_reefer_align.compressor_decay_step import (
    CompressorDecayStepper,
    CompressorModelState,
    ModelVersionConflictError,
    OptimizerScheduleConfig,
)
from trawler_reefer_align.reefer_load_reduce import ReducedGradientBatch


def _grad_batch(**overrides: object) -> ReducedGradientBatch:
    base = {
        "rule_version": "cal-v1",
        "active_count": 12,
        "masked_count": 2,
        "total_weight": 240.0,
        "grad_weights": (1.0, -0.5, 2.0, 0.25),
        "grad_bias": -1.5,
        "weighted_mse": 14.2,
        "shard_digest": "abcd1234",
    }
    base.update(overrides)
    return ReducedGradientBatch(**base)


class TestCompressorDecayStep(unittest.TestCase):
    def test_gradient_norm_clamping_caps_defrost_spike_updates(self) -> None:
        cfg = OptimizerScheduleConfig(base_lr=0.1, decay_rate=0.0, l2_penalty=0.0, max_grad_norm=2.0)
        stepper = CompressorDecayStepper(cfg)
        state = stepper.initial_state("cal-v1")
        huge_grad = _grad_batch(grad_weights=(300.0, 400.0, 0.0, 0.0), grad_bias=0.0)

        audit = stepper.apply_gradient_step(state, huge_grad)
        self.assertTrue(audit.was_clipped)
        self.assertAlmostEqual(audit.raw_grad_norm, 500.0, places=6)
        self.assertAlmostEqual(audit.clipped_grad_norm, 2.0, places=6)
        self.assertAlmostEqual(audit.state.weights[0], -0.1 * (2.0 * 300.0 / 500.0), places=9)
        self.assertAlmostEqual(audit.state.weights[1], -0.1 * (2.0 * 400.0 / 500.0), places=9)

    def test_learning_rate_decays_monotonically_to_min_floor(self) -> None:
        cfg = OptimizerScheduleConfig(base_lr=0.1, decay_rate=0.25, min_lr=0.01)
        stepper = CompressorDecayStepper(cfg)
        lrs = [stepper.compute_lr(step) for step in (0, 2, 10, 500)]
        self.assertEqual(lrs[0], 0.1)
        self.assertGreater(lrs[0], lrs[1])
        self.assertGreater(lrs[1], lrs[2])
        self.assertEqual(lrs[3], 0.01)

    def test_empty_gradient_batch_is_strict_noop(self) -> None:
        stepper = CompressorDecayStepper()
        state = CompressorModelState("cal-v1", step_index=3, weights=(1.0, 2.0, 3.0, 4.0), bias=5.0)
        empty = _grad_batch(active_count=0, total_weight=0.0, grad_weights=(9.0, 9.0, 9.0, 9.0))
        audit = stepper.apply_gradient_step(state, empty)
        self.assertEqual(audit.next_step, 3)
        self.assertEqual(audit.state, state)

    def test_version_mismatch_between_state_and_gradient_raises(self) -> None:
        stepper = CompressorDecayStepper()
        state = stepper.initial_state("cal-v1")
        with self.assertRaises(ModelVersionConflictError):
            stepper.apply_gradient_step(state, _grad_batch(rule_version="cal-v2"))

    def test_l2_weight_decay_pulls_weights_when_data_grad_zero(self) -> None:
        cfg = OptimizerScheduleConfig(base_lr=0.1, decay_rate=0.0, l2_penalty=0.5, max_grad_norm=10.0)
        stepper = CompressorDecayStepper(cfg)
        state = CompressorModelState("cal-v1", step_index=0, weights=(4.0, -2.0, 0.0, 0.0), bias=0.0)
        zero_grad = _grad_batch(grad_weights=(0.0, 0.0, 0.0, 0.0), grad_bias=0.0)
        audit = stepper.apply_gradient_step(state, zero_grad)
        self.assertAlmostEqual(audit.state.weights[0], 4.0 - 0.1 * (0.5 * 4.0), places=9)
        self.assertAlmostEqual(audit.state.weights[1], -2.0 - 0.1 * (0.5 * -2.0), places=9)

    def test_model_state_roundtrip_and_prediction(self) -> None:
        stepper = CompressorDecayStepper()
        state = CompressorModelState("cal-v2", 4, (2.0, -1.0, 0.5, 3.0), 10.0, last_loss=1.25)
        restored = CompressorModelState.from_dict(state.to_dict())
        self.assertEqual(restored, state)
        pred = stepper.predict_kw(restored, (1.0, 2.0, 4.0, 0.5))
        self.assertAlmostEqual(pred, 2.0 - 2.0 + 2.0 + 1.5 + 10.0, places=9)


if __name__ == "__main__":
    unittest.main()
