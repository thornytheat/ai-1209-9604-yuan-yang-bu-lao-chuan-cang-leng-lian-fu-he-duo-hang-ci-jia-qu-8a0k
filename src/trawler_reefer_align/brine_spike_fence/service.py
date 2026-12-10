"""Defrost surge gate, residual attenuation, and version-isolated fence service."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

from trawler_reefer_align.empty_bay_mask.contracts import MaskedHoldSample
from trawler_reefer_align.reefer_load_reduce.contracts import LoadAccumulatorShard

from .contracts import (
    FenceBufferSnapshot,
    FenceEvaluationResult,
    FenceHorizonLeakError,
    FenceVersionMismatchError,
    SpikeFenceConfig,
)


class BrineSpikeFence:
    """Guards regression updates against defrost spikes and isolates stale version state."""

    def __init__(
        self,
        active_version: str = "cal-v1",
        config: SpikeFenceConfig | None = None,
    ) -> None:
        self._active_version = active_version
        self._config = config or SpikeFenceConfig()
        self._voyage_surges: dict[str, dict[str, dict[tuple[str, str, str, int], float]]] = (
            defaultdict(lambda: defaultdict(dict))
        )

    @property
    def active_version(self) -> str:
        """Return currently enforced calibration version."""
        return self._active_version

    def set_active_version(self, version_id: str) -> None:
        """Advance active fence version without discarding historical audit unless isolated."""
        if not version_id:
            raise ValueError("version_id must be non-empty")
        self._active_version = version_id

    def evaluate_samples(
        self,
        samples: Sequence[MaskedHoldSample],
        predicted_targets: Sequence[float] | None = None,
        config: SpikeFenceConfig | None = None,
    ) -> FenceEvaluationResult:
        """Evaluate active samples for defrost surges and record version-scoped attenuations."""
        cfg = config or self._config
        if predicted_targets is not None and len(predicted_targets) != len(samples):
            raise ValueError("predicted_targets length must match samples length")

        attenuation_map: dict[tuple[str, str, str, int], float] = {}
        flagged_reasons: dict[tuple[str, str, str, int], str] = {}
        active_evaluated = 0
        surge_flagged = 0

        for idx, sample in enumerate(samples):
            if sample.rule_version != self._active_version:
                raise FenceVersionMismatchError(
                    f"sample {sample.canonical_key} belongs to {sample.rule_version!r}, "
                    f"active fence is {self._active_version!r}"
                )
            if not sample.is_active or sample.mask_value <= 0.0 or sample.weight <= 0.0:
                continue

            if cfg.max_horizon_epoch is not None and sample.epoch_sec > cfg.max_horizon_epoch:
                raise FenceHorizonLeakError(
                    f"sample epoch {sample.epoch_sec} breaches fence horizon {cfg.max_horizon_epoch}"
                )

            active_evaluated += 1
            pred = predicted_targets[idx] if predicted_targets is not None else sample.target_kw
            residual = abs(sample.target_kw - pred)
            defrost_hit = sample.defrost_delta_c >= cfg.defrost_delta_threshold
            residual_hit = residual > cfg.surge_huber_delta

            if defrost_hit or residual_hit:
                surge_flagged += 1
                if residual_hit:
                    huber_ratio = cfg.surge_huber_delta / residual
                    factor = min(cfg.attenuation_factor, huber_ratio)
                else:
                    factor = cfg.attenuation_factor
                factor = max(1e-4, min(1.0, factor))
                attenuation_map[sample.canonical_key] = factor
                reason = "DEFROST_AND_RESIDUAL" if (defrost_hit and residual_hit) else (
                    "DEFROST_SURGE" if defrost_hit else "RESIDUAL_SPIKE"
                )
                flagged_reasons[sample.canonical_key] = reason
                self._voyage_surges[self._active_version][sample.voyage_id][
                    sample.canonical_key
                ] = factor
            else:
                attenuation_map[sample.canonical_key] = 1.0

        return FenceEvaluationResult(
            rule_version=self._active_version,
            active_evaluated=active_evaluated,
            surge_flagged_count=surge_flagged,
            attenuation_map=attenuation_map,
            flagged_reasons=flagged_reasons,
        )

    def verify_shard_lineage(self, shard: LoadAccumulatorShard) -> None:
        """Verify that a folded shard belongs strictly to the active rule version."""
        if shard.rule_version != self._active_version:
            raise FenceVersionMismatchError(
                f"shard version {shard.rule_version!r} is isolated; "
                f"active fence requires {self._active_version!r}"
            )

    def purge_voyage(self, voyage_id: str, rule_version: str | None = None) -> int:
        """Remove retracted voyage attenuation entries from fence buffers."""
        target_ver = rule_version or self._active_version
        ver_map = self._voyage_surges.get(target_ver)
        if not ver_map or voyage_id not in ver_map:
            return 0
        removed = len(ver_map.pop(voyage_id))
        return removed

    def isolate_rollback(
        self,
        target_version: str,
        invalidated_versions: Iterable[str],
    ) -> list[str]:
        """Drop stale fence state for rolled-back versions and lock onto target_version."""
        dropped: list[str] = []
        for ver in invalidated_versions:
            if ver == target_version:
                continue
            if ver in self._voyage_surges:
                self._voyage_surges.pop(ver, None)
                dropped.append(ver)
        self._active_version = target_version
        return sorted(dropped)

    def snapshot(self) -> FenceBufferSnapshot:
        """Inspect active fence state across retained versions."""
        ver_surges = self._voyage_surges.get(self._active_version, {})
        counts = {vid: len(keys) for vid, keys in sorted(ver_surges.items())}
        return FenceBufferSnapshot(
            active_version=self._active_version,
            tracked_versions=tuple(sorted(self._voyage_surges.keys())),
            voyage_surge_counts=counts,
            total_attenuated=sum(counts.values()),
        )

    def voyage_attenuation_factors(
        self, voyage_id: str, rule_version: str | None = None
    ) -> dict[tuple[str, str, str, int], float]:
        """Return recorded attenuation multipliers for a specific voyage and version."""
        ver = rule_version or self._active_version
        ver_map = self._voyage_surges.get(ver, {})
        return dict(ver_map.get(voyage_id, {}))

    def check_sample_horizon(
        self, samples: Sequence[MaskedHoldSample], horizon_epoch: int
    ) -> int:
        """Verify all active samples obey the calibration horizon epoch."""
        checked = 0
        for sample in samples:
            if not sample.is_active or sample.mask_value <= 0.0:
                continue
            if sample.epoch_sec > horizon_epoch:
                raise FenceHorizonLeakError(
                    f"sample {sample.canonical_key} epoch {sample.epoch_sec} > {horizon_epoch}"
                )
            checked += 1
        return checked
