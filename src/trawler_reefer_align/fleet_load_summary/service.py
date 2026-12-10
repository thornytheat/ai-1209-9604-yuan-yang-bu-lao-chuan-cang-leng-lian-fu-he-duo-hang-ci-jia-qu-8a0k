"""Auditable fleet load summarization with robust anomaly boundaries and ledger reconciliation."""

from __future__ import annotations

import hashlib
import math
import statistics
import time
import tracemalloc
from collections import defaultdict
from typing import Any, Iterable, Sequence

from trawler_reefer_align.brine_spike_fence import BrineSpikeFence
from trawler_reefer_align.compressor_decay_step import CompressorDecayStepper, CompressorModelState
from trawler_reefer_align.empty_bay_mask import CalibrationProfile, EmptyBayMasker
from trawler_reefer_align.reefer_load_reduce import ReeferLoadReducer
from trawler_reefer_align.voyage_hold_ingest import (
    HoldTelemetryIngestor,
    RawHoldTelemetry,
    TaggedHoldRecord,
    VoyageWindowPolicy,
)

from .contracts import (
    CHANNEL_BRINE_TEMP,
    CHANNEL_CARGO_TONS,
    CHANNEL_TARGET_KW,
    DEFROST_SURGE_REASON,
    HoldVerdict,
    LedgerReconciliation,
    LoadRollup,
    ReplayedCommitArtifact,
    ResourceBudgetExceededError,
    ResourceUsage,
    RobustBoundary,
    SummaryBoundaryConfig,
    VERDICT_INACTIVE,
    VERDICT_NORMAL,
    VERDICT_QUARANTINED,
    VERDICT_WARMUP_GRACE,
    FleetLoadSummary,
)


_CHANNEL_FIELDS: tuple[tuple[str, str], ...] = (
    (CHANNEL_TARGET_KW, "target_kw"),
    (CHANNEL_BRINE_TEMP, "brine_temp_c"),
    (CHANNEL_CARGO_TONS, "cargo_tons"),
)


def _compensated_total(values: Iterable[float]) -> float:
    """Kahan compensated summation so totals are deterministic and cancellation-safe."""
    total = 0.0
    comp = 0.0
    for val in values:
        nxt = total + val
        if abs(total) >= abs(val):
            comp += (total - nxt) + val
        else:
            comp += (val - nxt) + total
        total = nxt
    return total + comp


def _median(values: Sequence[float]) -> float:
    return float(statistics.median(values))


def _robust_scale(values: Sequence[float], config: SummaryBoundaryConfig) -> tuple[float, float, float | None]:
    """Return (median, raw MAD, consistent scale) with a zero-spread safety floor."""
    med = _median(values)
    raw_mad = _median([abs(v - med) for v in values])
    scaled = raw_mad * config.mad_consistency
    if scaled <= config.mad_floor:
        return med, raw_mad, None
    return med, raw_mad, scaled


def _robust_z(value: float, median: float, scale: float | None) -> float:
    """Consistent robust z-score; zero-spread channels cannot false-flag any hold."""
    if scale is None:
        return 0.0
    return (value - median) / scale


class FleetLoadSummarizer:
    """Builds deterministic fleet load summaries whose baseline excludes masked and anomalous holds."""

    def __init__(
        self,
        config: SummaryBoundaryConfig | None = None,
        ingestor: HoldTelemetryIngestor | None = None,
        masker: EmptyBayMasker | None = None,
        reducer: ReeferLoadReducer | None = None,
        stepper: CompressorDecayStepper | None = None,
    ) -> None:
        self._config = config or SummaryBoundaryConfig()
        self._ingestor = ingestor or HoldTelemetryIngestor()
        self._masker = masker or EmptyBayMasker()
        self._reducer = reducer or ReeferLoadReducer()
        self._stepper = stepper or CompressorDecayStepper()

    @property
    def config(self) -> SummaryBoundaryConfig:
        return self._config

    # ------------------------------------------------------------------ boundaries
    def derive_boundaries(
        self, records: Sequence[TaggedHoldRecord]
    ) -> dict[str, dict[str, RobustBoundary]]:
        """Derive voyage-scoped median/MAD boundaries with a fleet fallback for thin voyages."""
        voyage_groups: dict[str, list[TaggedHoldRecord]] = defaultdict(list)
        fleet_active: list[TaggedHoldRecord] = []
        for rec in records:
            if rec.is_active and rec.effective_weight > 0.0:
                voyage_groups[rec.voyage_id].append(rec)
                fleet_active.append(rec)

        fleet_channels: dict[str, RobustBoundary] = {}
        for channel, field_name in _CHANNEL_FIELDS:
            values = [float(getattr(rec, field_name)) for rec in fleet_active]
            if values:
                med, mad, scale = _robust_scale(values, self._config)
                fleet_channels[channel] = RobustBoundary(
                    scope="FLEET", sample_size=len(values), source="FLEET",
                    median=med, mad=mad, scale=scale,
                )
            else:
                fleet_channels[channel] = RobustBoundary(
                    scope="FLEET", sample_size=0, source="FLEET",
                    median=0.0, mad=0.0, scale=None,
                )

        boundaries: dict[str, dict[str, RobustBoundary]] = {"FLEET": fleet_channels}
        for voyage_id in sorted(voyage_groups):
            group = voyage_groups[voyage_id]
            channel_map: dict[str, RobustBoundary] = {}
            thin = len(group) < self._config.min_voyage_sample_size
            for channel, field_name in _CHANNEL_FIELDS:
                values = [float(getattr(rec, field_name)) for rec in group]
                med = _median(values)
                if thin:
                    # Thin voyages cannot establish a trustworthy robust scale. Borrowing the
                    # fleet scale would false-flag legitimate brine bias, so z-breaches are
                    # disabled for the voyage and only the defrost surge gate remains active.
                    channel_map[channel] = RobustBoundary(
                        scope=voyage_id,
                        sample_size=len(group),
                        source="VOYAGE_INSUFFICIENT",
                        median=med,
                        mad=0.0,
                        scale=None,
                    )
                    continue
                med, mad, scale = _robust_scale(values, self._config)
                channel_map[channel] = RobustBoundary(
                    scope=voyage_id, sample_size=len(values), source="VOYAGE",
                    median=med, mad=mad, scale=scale,
                )
            boundaries[voyage_id] = channel_map
        return boundaries

    # ------------------------------------------------------------------ warmup rank
    def _warmup_ranks(self, records: Sequence[TaggedHoldRecord]) -> dict[tuple[Any, ...], int]:
        """Rank active slots within each physical hold by time; rank 1 is the hold's first live sample."""
        hold_groups: dict[tuple[str, str, str], list[TaggedHoldRecord]] = defaultdict(list)
        for rec in records:
            if rec.is_active and rec.effective_weight > 0.0:
                hold_groups[(rec.voyage_id, rec.vessel_id, rec.hold_slot)].append(rec)
        ranks: dict[tuple[Any, ...], int] = {}
        for group in hold_groups.values():
            ordered = sorted(group, key=lambda r: (r.epoch_sec, r.seq_no, r.canonical_key()))
            for idx, rec in enumerate(ordered, start=1):
                ranks[rec.canonical_key()] = idx
        return ranks

    # ------------------------------------------------------------------ classification
    def classify_records(
        self,
        records: Sequence[TaggedHoldRecord],
        boundaries: dict[str, dict[str, RobustBoundary]],
        attenuation_map: dict[tuple[Any, ...], float] | None = None,
    ) -> tuple[HoldVerdict, ...]:
        """Classify every hold into NORMAL / WARMUP_GRACE / QUARANTINED / INACTIVE with evidence."""
        ranks = self._warmup_ranks(records)
        verdicts: list[HoldVerdict] = []
        for rec in sorted(records, key=lambda r: r.canonical_key()):
            key = rec.canonical_key()
            atten = float((attenuation_map or {}).get(key, 1.0))
            if not rec.is_active or rec.effective_weight <= 0.0:
                verdicts.append(
                    HoldVerdict(
                        canonical_key=key,
                        voyage_id=rec.voyage_id,
                        vessel_id=rec.vessel_id,
                        hold_slot=rec.hold_slot,
                        seq_no=rec.seq_no,
                        epoch_sec=rec.epoch_sec,
                        hold_status=rec.hold_status,
                        verdict=VERDICT_INACTIVE,
                        is_active=False,
                        weight=0.0,
                        target_kw=0.0,
                        attenuation_factor=0.0,
                        warmup_eligible=False,
                        warmup_rank=0,
                        robust_z={},
                        breach_reasons=(),
                        inactive_reason=rec.inactive_reason,
                        boundary_source="NONE",
                        evidence={"masked": True, "inactive_reason": rec.inactive_reason},
                    )
                )
                continue

            voyage_bounds = boundaries.get(rec.voyage_id) or boundaries["FLEET"]
            z_map: dict[str, float] = {}
            strict_breaches: list[str] = []
            grace_breaches: list[str] = []
            evidence_bounds: dict[str, dict[str, Any]] = {}
            for channel, field_name in _CHANNEL_FIELDS:
                boundary = voyage_bounds[channel]
                value = float(getattr(rec, field_name))
                z = _robust_z(value, boundary.median, boundary.scale)
                z_map[channel] = z
                evidence_bounds[channel] = {
                    "value": round(value, 9),
                    "median": round(boundary.median, 9),
                    "scale": None if boundary.scale is None else round(boundary.scale, 9),
                    "robust_z": round(z, 6),
                    "source": boundary.source,
                }
                if abs(z) > self._config.strict_z:
                    strict_breaches.append(channel)
                if abs(z) > self._config.grace_z:
                    grace_breaches.append(channel)

            defrost_hit = rec.defrost_delta_c >= self._config.defrost_delta_threshold
            if defrost_hit:
                strict_breaches.append(DEFROST_SURGE_REASON)
                grace_breaches.append(DEFROST_SURGE_REASON)

            rank = ranks.get(key, 1)
            warmup_eligible = (
                rec.hold_status in self._config.warmup_statuses
                and rank <= self._config.warmup_max_active_rank
            )

            if not strict_breaches:
                verdict = VERDICT_NORMAL
            elif warmup_eligible and not grace_breaches:
                verdict = VERDICT_WARMUP_GRACE
            else:
                verdict = VERDICT_QUARANTINED

            verdicts.append(
                HoldVerdict(
                    canonical_key=key,
                    voyage_id=rec.voyage_id,
                    vessel_id=rec.vessel_id,
                    hold_slot=rec.hold_slot,
                    seq_no=rec.seq_no,
                    epoch_sec=rec.epoch_sec,
                    hold_status=rec.hold_status,
                    verdict=verdict,
                    is_active=True,
                    weight=float(rec.effective_weight),
                    target_kw=float(rec.target_kw),
                    attenuation_factor=atten,
                    warmup_eligible=warmup_eligible,
                    warmup_rank=rank,
                    robust_z=z_map,
                    breach_reasons=tuple(dict.fromkeys(strict_breaches)),
                    inactive_reason="",
                    boundary_source=voyage_bounds[CHANNEL_TARGET_KW].source,
                    evidence={
                        "boundaries": evidence_bounds,
                        "defrost_delta_c": round(rec.defrost_delta_c, 6),
                        "defrost_threshold": self._config.defrost_delta_threshold,
                        "strict_z": self._config.strict_z,
                        "grace_z": self._config.grace_z,
                        "warmup_statuses": list(self._config.warmup_statuses),
                    },
                )
            )
        return tuple(verdicts)

    # ------------------------------------------------------------------ rollups
    def build_rollups(self, verdicts: Sequence[HoldVerdict]) -> tuple[
        LoadRollup, dict[str, LoadRollup], dict[str, LoadRollup]
    ]:
        """Aggregate fleet, voyage, and vessel rollups; baseline statistics use NORMAL holds only."""
        fleet = self._rollup_for_scope("FLEET", verdicts)
        voyage_map: dict[str, list[HoldVerdict]] = defaultdict(list)
        vessel_map: dict[str, list[HoldVerdict]] = defaultdict(list)
        for verdict in verdicts:
            voyage_map[verdict.voyage_id].append(verdict)
            vessel_map[verdict.vessel_id].append(verdict)
        voyage_rollups = {
            vid: self._rollup_for_scope(vid, items)
            for vid, items in sorted(voyage_map.items())
        }
        vessel_rollups = {
            vid: self._rollup_for_scope(vid, items)
            for vid, items in sorted(vessel_map.items())
        }
        return fleet, voyage_rollups, vessel_rollups

    def _rollup_for_scope(self, scope: str, verdicts: Sequence[HoldVerdict]) -> LoadRollup:
        active = [v for v in verdicts if v.is_active]
        normal = [v for v in active if v.verdict == VERDICT_NORMAL]
        warmup = [v for v in active if v.verdict == VERDICT_WARMUP_GRACE]
        quarantined = [v for v in active if v.verdict == VERDICT_QUARANTINED]

        gross = _compensated_total(v.weight for v in active)
        baseline_weight = _compensated_total(v.weight for v in normal)
        warmup_weight = _compensated_total(v.weight for v in warmup)
        quarantined_weight = _compensated_total(v.weight for v in quarantined)

        baseline_targets = [v.target_kw for v in normal]
        if baseline_targets:
            mean_kw = float(statistics.fmean(baseline_targets))
            pstdev_kw = float(statistics.pstdev(baseline_targets)) if len(baseline_targets) > 1 else 0.0
            min_kw = float(min(baseline_targets))
            max_kw = float(max(baseline_targets))
        else:
            mean_kw = pstdev_kw = min_kw = max_kw = 0.0

        return LoadRollup(
            scope=scope,
            active_count=len(active),
            inactive_count=sum(1 for v in verdicts if not v.is_active),
            normal_count=len(normal),
            warmup_grace_count=len(warmup),
            quarantined_count=len(quarantined),
            gross_cargo_tons=gross,
            baseline_cargo_tons=baseline_weight,
            warmup_cargo_tons=warmup_weight,
            quarantined_cargo_tons=quarantined_weight,
            baseline_sample_count=len(baseline_targets),
            baseline_mean_target_kw=mean_kw,
            baseline_pstdev_target_kw=pstdev_kw,
            baseline_min_target_kw=min_kw,
            baseline_max_target_kw=max_kw,
        )

    # ------------------------------------------------------------------ digest
    def compute_digest(
        self,
        rule_version: str,
        verdicts: Sequence[HoldVerdict],
    ) -> str:
        """Hash canonical per-hold verdicts; identical active ledger state yields an identical digest.

        lock_rev is intentionally excluded: idempotent reruns and retract/recommit cycles that
        restore the same active set must produce the same reviewable fingerprint.
        """
        hasher = hashlib.sha256()
        hasher.update(f"version={rule_version}".encode("utf-8"))
        for verdict in sorted(verdicts, key=lambda v: v.canonical_key):
            # Inactive/empty bays carry no weight and must not influence the reviewable fingerprint.
            if not verdict.is_active:
                continue
            reasons = ",".join(verdict.breach_reasons)
            line = (
                f"|{verdict.canonical_key[0]}:{verdict.canonical_key[1]}:"
                f"{verdict.canonical_key[2]}:{verdict.canonical_key[3]}"
                f":{verdict.verdict}:w={verdict.weight!r}:y={verdict.target_kw!r}"
                f":a={verdict.attenuation_factor!r}:r={reasons}"
            )
            hasher.update(line.encode("utf-8"))
        return hasher.hexdigest()

    # ------------------------------------------------------------------ standalone build
    def build_from_frames(
        self,
        frames: Sequence[RawHoldTelemetry | dict[str, Any]],
        calibration: CalibrationProfile,
        policy: VoyageWindowPolicy | None = None,
        lock_rev: int = 0,
        generated_at_epoch: int = 0,
    ) -> FleetLoadSummary:
        """Build a summary directly from frames (no ledger), with resource budget enforcement."""
        tagged, _ = self._ingestor.validate_and_tag(frames, policy=policy, canonical_order=True)
        (verdicts, rollups, boundaries, digest), usage = self.measure(
            lambda: self._assemble(tagged, calibration, lock_rev, attenuation_map={})
        )
        reconciliation = self._empty_reconciliation(calibration.version_id, lock_rev, tagged)
        return FleetLoadSummary(
            rule_version=calibration.version_id,
            lock_rev=lock_rev,
            generated_at_epoch=generated_at_epoch,
            boundary_config=self._config.to_dict(),
            boundaries=boundaries,
            fleet_rollup=rollups[0],
            voyage_rollups=rollups[1],
            vessel_rollups=rollups[2],
            verdicts=verdicts,
            reconciliation=reconciliation,
            resource_usage=usage,
            summary_digest=digest,
        )

    def _assemble(
        self,
        tagged: Sequence[TaggedHoldRecord],
        calibration: CalibrationProfile,
        lock_rev: int,
        attenuation_map: dict[tuple[Any, ...], float],
    ) -> tuple[
        tuple[HoldVerdict, ...],
        tuple[LoadRollup, dict[str, LoadRollup], dict[str, LoadRollup]],
        dict[str, dict[str, RobustBoundary]],
        str,
    ]:
        boundaries = self.derive_boundaries(tagged)
        verdicts = self.classify_records(tagged, boundaries, attenuation_map=attenuation_map)
        fleet, voyage_rollups, vessel_rollups = self.build_rollups(verdicts)
        digest = self.compute_digest(calibration.version_id, verdicts)
        return verdicts, (fleet, voyage_rollups, vessel_rollups), boundaries, digest

    # ------------------------------------------------------------------ ledger replay
    def replay_ledger_commits(
        self,
        commits: Sequence[Any],
        calibration: CalibrationProfile,
        fence: BrineSpikeFence,
        policy: VoyageWindowPolicy | None = None,
    ) -> tuple[
        tuple[HoldVerdict, ...],
        tuple[ReplayedCommitArtifact, ...],
        dict[tuple[Any, ...], float],
        list[TaggedHoldRecord],
    ]:
        """Replay every ACTIVE ledger commit through the exact production pipeline."""
        state: CompressorModelState = self._stepper.initial_state(calibration.version_id)
        all_tagged: list[TaggedHoldRecord] = []
        attenuation: dict[tuple[Any, ...], float] = {}
        artifacts: list[ReplayedCommitArtifact] = []

        for commit in commits:
            fence.purge_voyage(commit.voyage_id, calibration.version_id)
            tagged, _ = self._ingestor.validate_and_tag(
                commit.records_payload, policy=policy, canonical_order=True
            )
            stabilized, _ = self._masker.mask_and_stabilize(tagged, calibration)
            preds = [
                self._stepper.predict_kw(state, sample.features) if sample.is_active else 0.0
                for sample in stabilized
            ]
            fence_result = fence.evaluate_samples(stabilized, predicted_targets=preds)
            attenuation.update(fence_result.attenuation_map)
            shard = self._reducer.fold_samples(
                stabilized,
                rule_version=calibration.version_id,
                attenuation_map=fence_result.attenuation_map,
            )
            fence.verify_shard_lineage(shard)
            grad_batch = self._reducer.gradient_from_shard(shard, state.weights, state.bias)
            state = self._stepper.apply_gradient_step(state, grad_batch).state
            all_tagged.extend(tagged)
            artifacts.append(
                ReplayedCommitArtifact(
                    commit_id=commit.commit_id,
                    idempotency_key=commit.idempotency_key,
                    voyage_id=commit.voyage_id,
                    rule_version=commit.rule_version,
                    stored_shard_digest=commit.shard_digest,
                    stored_active_count=commit.active_count,
                    stored_masked_count=commit.masked_count,
                    stored_total_weight=commit.total_weight,
                    recomputed_shard_digest=shard.shard_digest,
                    recomputed_active_count=shard.active_count,
                    recomputed_masked_count=shard.masked_count,
                    recomputed_total_weight=float(shard.total_weight),
                )
            )

        deduped = self._dedupe_tagged(all_tagged)
        boundaries = self.derive_boundaries(deduped)
        verdicts = self.classify_records(deduped, boundaries, attenuation_map=attenuation)
        return tuple(artifacts), verdicts, attenuation, deduped

    @staticmethod
    def _dedupe_tagged(records: Sequence[TaggedHoldRecord]) -> list[TaggedHoldRecord]:
        """Collapse exact duplicate canonical keys (idempotent reruns) deterministically."""
        unique: dict[tuple[Any, ...], TaggedHoldRecord] = {}
        for rec in records:
            unique.setdefault(rec.canonical_key(), rec)
        return [unique[k] for k in sorted(unique)]

    def reconcile(
        self,
        rule_version: str,
        lock_rev: int,
        commits: Sequence[Any],
        artifacts: Sequence[ReplayedCommitArtifact],
        gross_cargo_weight: float,
        replayed_effective_weight: float,
    ) -> LedgerReconciliation:
        """Compare replayed shards against ledger rows; every mismatch is named for review."""
        mismatches: list[str] = []
        digest_match = True
        ledger_active = ledger_masked = 0
        ledger_weight_parts: list[float] = []

        commit_by_id = {commit.commit_id: commit for commit in commits}
        for artifact in artifacts:
            stored = commit_by_id.get(artifact.commit_id)
            if stored is None:
                mismatches.append(f"commit {artifact.commit_id} missing from ledger")
                digest_match = False
                continue
            ledger_active += stored.active_count
            ledger_masked += stored.masked_count
            ledger_weight_parts.append(stored.total_weight)
            if stored.shard_digest != artifact.recomputed_shard_digest:
                digest_match = False
                mismatches.append(
                    f"commit {artifact.commit_id} shard digest mismatch: "
                    f"ledger={stored.shard_digest} replay={artifact.recomputed_shard_digest}"
                )
            if stored.active_count != artifact.recomputed_active_count:
                mismatches.append(f"commit {artifact.commit_id} active_count mismatch")
            if stored.masked_count != artifact.recomputed_masked_count:
                mismatches.append(f"commit {artifact.commit_id} masked_count mismatch")

        ledger_total = _compensated_total(ledger_weight_parts)
        replayed_active = sum(a.recomputed_active_count for a in artifacts)
        replayed_masked = sum(a.recomputed_masked_count for a in artifacts)
        abs_diff = abs(ledger_total - replayed_effective_weight)
        denom = max(abs(ledger_total), abs(replayed_effective_weight), 1e-12)
        rel_diff = abs_diff / denom

        if len(commits) != len(artifacts):
            mismatches.append(
                f"commit count mismatch: ledger={len(commits)} replay={len(artifacts)}"
            )
        if ledger_active != replayed_active:
            mismatches.append(
                f"fleet active_count mismatch: ledger={ledger_active} replay={replayed_active}"
            )
        if ledger_masked != replayed_masked:
            mismatches.append(
                f"fleet masked_count mismatch: ledger={ledger_masked} replay={replayed_masked}"
            )
        if rel_diff > self._config.weight_rel_tolerance:
            mismatches.append(
                f"total_weight mismatch: ledger={ledger_total!r} replay={replayed_effective_weight!r}"
            )

        ledger_ids = tuple(sorted(c.commit_id for c in commits))
        ledger_voyages = tuple(sorted({c.voyage_id for c in commits}))
        replay_voyages = tuple(sorted({a.voyage_id for a in artifacts}))
        reconciled = digest_match and not mismatches
        return LedgerReconciliation(
            rule_version=rule_version,
            lock_rev=lock_rev,
            ledger_commit_count=len(commits),
            replayed_commit_count=len(artifacts),
            ledger_commit_ids=ledger_ids,
            ledger_voyage_ids=ledger_voyages,
            replayed_voyage_ids=replay_voyages,
            ledger_active_count=ledger_active,
            replayed_active_count=replayed_active,
            ledger_masked_count=ledger_masked,
            replayed_masked_count=replayed_masked,
            ledger_total_weight=ledger_total,
            replayed_effective_weight=replayed_effective_weight,
            gross_cargo_weight=gross_cargo_weight,
            weight_abs_diff=abs_diff,
            weight_rel_diff=rel_diff,
            per_commit_digest_match=digest_match,
            reconciled=reconciled,
            mismatches=tuple(mismatches),
        )

    # ------------------------------------------------------------------ resource guard
    def measure(self, build_callable: Any) -> tuple[Any, ResourceUsage]:
        """Run a summary build under tracemalloc and enforce the production time/memory ceiling."""
        started_here = not tracemalloc.is_tracing()
        if started_here:
            tracemalloc.start()
        t0 = time.perf_counter()
        result = build_callable()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if started_here:
            tracemalloc.stop()
        peak_kib = peak_bytes / 1024.0
        within = (
            elapsed_ms <= self._config.time_budget_ms
            and peak_kib <= self._config.memory_budget_kib
        )
        usage = ResourceUsage(
            elapsed_ms=elapsed_ms,
            peak_memory_kib=peak_kib,
            time_budget_ms=self._config.time_budget_ms,
            memory_budget_kib=self._config.memory_budget_kib,
            within_budget=within,
        )
        if not within:
            raise ResourceBudgetExceededError(
                f"summary protection budget breached: elapsed_ms={elapsed_ms:.3f} "
                f"(cap {self._config.time_budget_ms}), peak_kib={peak_kib:.2f} "
                f"(cap {self._config.memory_budget_kib})"
            )
        return result, usage

    def _empty_reconciliation(
        self, rule_version: str, lock_rev: int, tagged: Sequence[TaggedHoldRecord]
    ) -> LedgerReconciliation:
        active = [r for r in tagged if r.is_active and r.effective_weight > 0.0]
        gross = _compensated_total(r.effective_weight for r in active)
        return LedgerReconciliation(
            rule_version=rule_version,
            lock_rev=lock_rev,
            ledger_commit_count=0,
            replayed_commit_count=0,
            ledger_commit_ids=(),
            ledger_voyage_ids=(),
            replayed_voyage_ids=(),
            ledger_active_count=0,
            replayed_active_count=0,
            ledger_masked_count=len(tagged) - len(active),
            replayed_masked_count=len(tagged) - len(active),
            ledger_total_weight=0.0,
            replayed_effective_weight=0.0,
            gross_cargo_weight=gross,
            weight_abs_diff=0.0,
            weight_rel_diff=0.0,
            per_commit_digest_match=True,
            reconciled=True,
            mismatches=(),
        )
