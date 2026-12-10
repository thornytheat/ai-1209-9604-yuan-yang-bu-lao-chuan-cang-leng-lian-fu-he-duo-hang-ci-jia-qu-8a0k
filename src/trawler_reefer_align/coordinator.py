"""End-to-end fleet cold-chain regression coordinator spanning all 7 domain modules."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

from trawler_reefer_align.brine_spike_fence import BrineSpikeFence, SpikeFenceConfig
from trawler_reefer_align.compressor_decay_step import (
    CompressorDecayStepper,
    CompressorModelState,
    OptimizerScheduleConfig,
)
from trawler_reefer_align.empty_bay_mask import (
    BayMaskConfig,
    CalibrationProfile,
    EmptyBayMasker,
)
from trawler_reefer_align.fleet_wal_store import (
    CalibrationVersionRecord,
    CommitReceipt,
    FleetWalLedger,
    RollbackResult,
)
from trawler_reefer_align.fleet_load_summary import (
    FleetLoadSummarizer,
    FleetLoadSummary,
    HoldVerdict,
    SummaryBoundaryConfig,
)
from trawler_reefer_align.hold_reconcile_bench import HoldReconcileBench
from trawler_reefer_align.reefer_load_reduce import ReeferLoadReducer
from trawler_reefer_align.voyage_hold_ingest import (
    HoldTelemetryIngestor,
    RawHoldTelemetry,
    VoyageWindowPolicy,
)


def _compensated_verdicted_weight(verdicts: Iterable[HoldVerdict]) -> float:
    """Sum fence-attenuated active hold weight, matching the ledger shard effective weight."""
    total = 0.0
    comp = 0.0
    for verdict in verdicts:
        if not verdict.is_active:
            continue
        val = verdict.weight * verdict.attenuation_factor
        nxt = total + val
        if abs(total) >= abs(val):
            comp += (total - nxt) + val
        else:
            comp += (val - nxt) + total
        total = nxt
    return total + comp


def load_defaults_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load runtime defaults from config/defaults.json if present."""
    candidate = Path(config_path) if config_path else (
        Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    )
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {}


class FleetRegressionCoordinator:
    """Coordinates telemetry intake, masking, reduction, stepping, fence, and WAL ledger."""

    def __init__(
        self,
        db_path: str = ":memory:",
        config_path: str | Path | None = None,
    ) -> None:
        cfg = load_defaults_config(config_path)
        cal_cfg = cfg.get("calibration_defaults", {})
        ingest_cfg = cfg.get("ingest", {})
        mask_cfg = cfg.get("mask", {})
        opt_cfg = cfg.get("optimizer", {})
        fence_cfg = cfg.get("fence", {})
        summary_cfg = cfg.get("fleet_load_summary", {})

        self._ledger = FleetWalLedger(
            db_path=db_path,
            default_version=str(cal_cfg.get("version", "cal-v1")),
            default_brine_offset_c=float(cal_cfg.get("brine_offset_c", -60.0)),
            default_compressor_gain=float(cal_cfg.get("compressor_gain", 1.0)),
            default_ambient_coeff=float(cal_cfg.get("ambient_coeff", 0.35)),
        )
        sentinels = tuple(float(v) for v in ingest_cfg.get("missing_sentinels", (-999.0, -9999.0, -32768.0)))
        self._default_policy = VoyageWindowPolicy(
            missing_sentinels=sentinels,
            min_hold_temp_c=float(ingest_cfg.get("min_hold_temp_c", -85.0)),
            max_hold_temp_c=float(ingest_cfg.get("max_hold_temp_c", 45.0)),
        )
        self._ingestor = HoldTelemetryIngestor(self._default_policy)
        self._masker = EmptyBayMasker(
            BayMaskConfig(std_floor=float(mask_cfg.get("std_floor", 1e-9)))
        )
        self._reducer = ReeferLoadReducer()
        self._stepper = CompressorDecayStepper(
            OptimizerScheduleConfig(
                base_lr=float(opt_cfg.get("base_lr", 0.05)),
                decay_rate=float(opt_cfg.get("decay_rate", 0.08)),
                l2_penalty=float(opt_cfg.get("l2_penalty", 0.001)),
                max_grad_norm=float(opt_cfg.get("max_grad_norm", 4.0)),
            )
        )
        self._fence_cfg = SpikeFenceConfig(
            defrost_delta_threshold=float(fence_cfg.get("defrost_delta_c", 12.0)),
            surge_huber_delta=float(fence_cfg.get("surge_huber_delta", 3.5)),
            attenuation_factor=float(fence_cfg.get("attenuation_factor", 0.25)),
        )
        active_ver = self._ledger.get_active_version()
        self._fence = BrineSpikeFence(active_version=active_ver.version_id, config=self._fence_cfg)
        self._bench = HoldReconcileBench()
        self._summary_config = SummaryBoundaryConfig.from_mapping(summary_cfg)
        self._summarizer = FleetLoadSummarizer(
            config=self._summary_config,
            ingestor=self._ingestor,
            masker=self._masker,
            reducer=self._reducer,
            stepper=self._stepper,
        )
        self._model_state = self._rebuild_state_for_version(active_ver)

    def close(self) -> None:
        """Close the underlying SQLite WAL ledger."""
        self._ledger.close()

    @property
    def ledger(self) -> FleetWalLedger:
        """Expose underlying WAL ledger."""
        return self._ledger

    @property
    def model_state(self) -> CompressorModelState:
        """Return current active compressor regression checkpoint."""
        return self._model_state

    @property
    def fence(self) -> BrineSpikeFence:
        """Return active defrost surge and version isolation fence."""
        return self._fence

    @staticmethod
    def _to_profile(ver: CalibrationVersionRecord) -> CalibrationProfile:
        return CalibrationProfile(
            version_id=ver.version_id,
            brine_offset_c=ver.brine_offset_c,
            compressor_gain=ver.compressor_gain,
            ambient_coeff=ver.ambient_coeff,
        )

    def _compute_voyage_step(
        self,
        frames: Iterable[RawHoldTelemetry | dict[str, Any]],
        cal_ver: CalibrationVersionRecord,
        base_state: CompressorModelState,
        policy: VoyageWindowPolicy | None = None,
    ) -> tuple[list[dict[str, Any]], Any, CompressorModelState, int, int]:
        profile = self._to_profile(cal_ver)
        tagged, _ = self._ingestor.validate_and_tag(
            frames, policy=policy or self._default_policy, canonical_order=True
        )
        stabilized, _ = self._masker.mask_and_stabilize(tagged, profile)
        preds = [
            self._stepper.predict_kw(base_state, sample.features) if sample.is_active else 0.0
            for sample in stabilized
        ]
        fence_res = self._fence.evaluate_samples(stabilized, predicted_targets=preds)
        shard = self._reducer.fold_samples(
            stabilized,
            rule_version=cal_ver.version_id,
            attenuation_map=fence_res.attenuation_map,
        )
        self._fence.verify_shard_lineage(shard)
        grad_batch = self._reducer.gradient_from_shard(shard, base_state.weights, base_state.bias)
        step_report = self._stepper.apply_gradient_step(base_state, grad_batch)
        serialized = [
            item.to_dict() if isinstance(item, RawHoldTelemetry) else dict(item)
            for item in frames
        ]
        return serialized, shard, step_report.state, fence_res.surge_flagged_count, len(tagged)

    def _rebuild_state_for_version(
        self, cal_ver: CalibrationVersionRecord
    ) -> CompressorModelState:
        self._fence.set_active_version(cal_ver.version_id)
        state = self._stepper.initial_state(cal_ver.version_id)
        active_commits = self._ledger.list_active_commits(cal_ver.version_id)
        for commit in active_commits:
            self._fence.purge_voyage(commit.voyage_id, cal_ver.version_id)
            _, _, state, _, _ = self._compute_voyage_step(
                commit.records_payload,
                cal_ver=cal_ver,
                base_state=state,
            )
        return state

    def publish_calibration_version(
        self,
        version_id: str,
        brine_offset_c: float,
        compressor_gain: float,
        ambient_coeff: float,
        expected_lock_rev: int | None = None,
    ) -> CalibrationVersionRecord:
        """Publish a new calibration rule version and synchronize fence and model state."""
        rev = self._ledger.get_active_version().lock_rev if expected_lock_rev is None else expected_lock_rev
        new_ver = self._ledger.publish_calibration_version(
            version_id=version_id,
            brine_offset_c=brine_offset_c,
            compressor_gain=compressor_gain,
            ambient_coeff=ambient_coeff,
            expected_lock_rev=rev,
        )
        self._fence.set_active_version(new_ver.version_id)
        self._model_state = self._stepper.initial_state(new_ver.version_id)
        return new_ver

    def submit_voyage_batch(
        self,
        voyage_id: str,
        frames: Sequence[RawHoldTelemetry | dict[str, Any]],
        idempotency_key: str,
        expected_lock_rev: int | None = None,
        policy: VoyageWindowPolicy | None = None,
    ) -> dict[str, Any]:
        """Ingest, mask, fence, reduce, step, and persist a voyage batch under WAL lock."""
        frame_list = list(frames)
        active_ver = self._ledger.get_active_version()
        rev = active_ver.lock_rev if expected_lock_rev is None else expected_lock_rev

        serialized, shard, next_state, surge_count, tagged_count = self._compute_voyage_step(
            frame_list,
            cal_ver=active_ver,
            base_state=self._model_state,
            policy=policy,
        )
        receipt: CommitReceipt = self._ledger.commit_voyage(
            idempotency_key=idempotency_key,
            voyage_id=voyage_id,
            rule_version=active_ver.version_id,
            expected_lock_rev=rev,
            shard_digest=shard.shard_digest,
            active_count=shard.active_count,
            masked_count=shard.masked_count,
            total_weight=float(shard.total_weight),
            records_payload=serialized,
            model_state=next_state,
        )
        if not receipt.deduplicated:
            self._model_state = next_state

        return {
            "receipt": {
                "commit_id": receipt.commit_id,
                "idempotency_key": receipt.idempotency_key,
                "voyage_id": receipt.voyage_id,
                "rule_version": receipt.rule_version,
                "lock_rev": receipt.lock_rev,
                "deduplicated": receipt.deduplicated,
                "shard_digest": receipt.shard_digest,
            },
            "tagged_count": tagged_count,
            "active_count": shard.active_count,
            "masked_count": shard.masked_count,
            "surge_flagged_count": surge_count,
            "model_state": self._model_state.to_dict(),
        }

    def retract_voyage(
        self,
        voyage_id: str,
        expected_lock_rev: int | None = None,
        reason: str = "late_shard_retraction",
    ) -> dict[str, Any]:
        """Retract a voyage shard, purge its surge buffer, and rebuild clean weights."""
        active_ver = self._ledger.get_active_version()
        rev = active_ver.lock_rev if expected_lock_rev is None else expected_lock_rev
        next_rev, remaining = self._ledger.retract_voyage(
            voyage_id=voyage_id,
            expected_lock_rev=rev,
            reason=reason,
        )
        purged_surges = self._fence.purge_voyage(voyage_id, active_ver.version_id)
        self._model_state = self._rebuild_state_for_version(active_ver)
        return {
            "retracted_voyage": voyage_id,
            "rule_version": active_ver.version_id,
            "lock_rev": next_rev,
            "purged_fence_entries": purged_surges,
            "remaining_active_commits": len(remaining),
            "model_state": self._model_state.to_dict(),
        }

    def rollback_to_version(
        self,
        target_version: str,
        expected_lock_rev: int | None = None,
        reason: str = "calibration_rollback",
    ) -> dict[str, Any]:
        """Roll back active calibration version and isolate superseded dirty state."""
        active_ver = self._ledger.get_active_version()
        rev = active_ver.lock_rev if expected_lock_rev is None else expected_lock_rev
        rb: RollbackResult = self._ledger.rollback_to_version(
            target_version=target_version,
            expected_lock_rev=rev,
            reason=reason,
        )
        dropped_fence_vers = self._fence.isolate_rollback(
            rb.target_version.version_id,
            rb.invalidated_versions,
        )
        self._model_state = self._rebuild_state_for_version(rb.target_version)
        return {
            "target_version": rb.target_version.to_dict(),
            "invalidated_versions": list(rb.invalidated_versions),
            "rolled_back_voyages": list(rb.rolled_back_voyages),
            "dropped_fence_versions": dropped_fence_vers,
            "retained_active_commits": rb.retained_active_commits,
            "model_state": self._model_state.to_dict(),
        }

    def get_state_summary(self) -> dict[str, Any]:
        """Return active calibration version, WAL mode, fence snapshot, and model weights."""
        active_ver = self._ledger.get_active_version()
        active_commits = self._ledger.list_active_commits(active_ver.version_id)
        fence_snap = self._fence.snapshot()
        return {
            "journal_mode": self._ledger.journal_mode(),
            "active_version": active_ver.to_dict(),
            "active_commit_count": len(active_commits),
            "model_state": self._model_state.to_dict(),
            "fence": {
                "active_version": fence_snap.active_version,
                "tracked_versions": list(fence_snap.tracked_versions),
                "total_attenuated": fence_snap.total_attenuated,
            },
        }

    def run_parity_check(self, item_count: int = 120) -> dict[str, Any]:
        """Run multi-mode parity reconciliation using the active calibration version."""
        active_ver = self._ledger.get_active_version()
        frames = self._bench.generate_fleet_frames(item_count=item_count, seed=42)
        report = self._bench.verify_four_mode_parity(
            frames,
            calibration=self._to_profile(active_ver),
            initial_state=self._stepper.initial_state(active_ver.version_id),
        )
        return report.to_dict()

    @property
    def summarizer(self) -> FleetLoadSummarizer:
        """Expose the auditable fleet load summarizer."""
        return self._summarizer

    def build_fleet_load_summary(self, now_epoch: int | None = None) -> FleetLoadSummary:
        """Replay ACTIVE ledger commits and produce a reviewable summary reconciled with the ledger.

        The replay walks the exact ingest -> mask -> fence -> reduce -> step pipeline used by
        commits, so retractions, rollbacks, and idempotent reruns leave a summary that matches
        the ledger. Empty bays carry zero weight and anomalous holds never alter NORMAL baselines.
        """
        active_ver = self._ledger.get_active_version()
        profile = self._to_profile(active_ver)
        commits = self._ledger.list_active_commits(active_ver.version_id)

        def _build() -> tuple[Any, ...]:
            artifacts, verdicts, _atten, deduped = self._summarizer.replay_ledger_commits(
                commits,
                calibration=profile,
                fence=self._fence,
                policy=self._default_policy,
            )
            fleet_rollup, voyage_rollups, vessel_rollups = self._summarizer.build_rollups(verdicts)
            boundaries = self._summarizer.derive_boundaries(deduped)
            gross_weight = fleet_rollup.gross_cargo_tons
            effective_weight = _compensated_verdicted_weight(verdicts)
            reconciliation = self._summarizer.reconcile(
                rule_version=active_ver.version_id,
                lock_rev=active_ver.lock_rev,
                commits=commits,
                artifacts=artifacts,
                gross_cargo_weight=gross_weight,
                replayed_effective_weight=effective_weight,
            )
            digest = self._summarizer.compute_digest(active_ver.version_id, verdicts)
            return verdicts, fleet_rollup, voyage_rollups, vessel_rollups, boundaries, reconciliation, digest

        (
            verdicts,
            fleet_rollup,
            voyage_rollups,
            vessel_rollups,
            boundaries,
            reconciliation,
            digest,
        ), usage = self._summarizer.measure(_build)

        return FleetLoadSummary(
            rule_version=active_ver.version_id,
            lock_rev=active_ver.lock_rev,
            generated_at_epoch=int(time.time()) if now_epoch is None else int(now_epoch),
            boundary_config=self._summary_config.to_dict(),
            boundaries=boundaries,
            fleet_rollup=fleet_rollup,
            voyage_rollups=voyage_rollups,
            vessel_rollups=vessel_rollups,
            verdicts=verdicts,
            reconciliation=reconciliation,
            resource_usage=usage,
            summary_digest=digest,
        )
