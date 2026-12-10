"""SQLite WAL ledger for calibration versions, idempotent commits, retraction, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any, Sequence

from trawler_reefer_align.compressor_decay_step.contracts import CompressorModelState

from .contracts import (
    CalibrationVersionRecord,
    CommitReceipt,
    LedgerError,
    OptimisticLockConflictError,
    RollbackResult,
    UnknownVersionError,
    VoyageCommitRecord,
    VoyageNotFoundError,
)


class FleetWalLedger:
    """Thread-safe SQLite WAL persistence ledger for fleet calibration state."""

    def __init__(
        self,
        db_path: str = ":memory:",
        default_version: str = "cal-v1",
        default_brine_offset_c: float = -60.0,
        default_compressor_gain: float = 1.0,
        default_ambient_coeff: float = 0.35,
    ) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()
        self._ensure_default_version(
            default_version, default_brine_offset_c, default_compressor_gain, default_ambient_coeff
        )

    def _configure_pragmas(self) -> None:
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS calibration_versions (
                version_id TEXT PRIMARY KEY, seq_order INTEGER NOT NULL, parent_version TEXT,
                brine_offset_c REAL NOT NULL, compressor_gain REAL NOT NULL, ambient_coeff REAL NOT NULL,
                lock_rev INTEGER NOT NULL, is_active INTEGER NOT NULL, created_at_epoch INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS voyage_commits (
                commit_id INTEGER PRIMARY KEY AUTOINCREMENT, idempotency_key TEXT NOT NULL UNIQUE,
                voyage_id TEXT NOT NULL, rule_version TEXT NOT NULL, shard_digest TEXT NOT NULL,
                active_count INTEGER NOT NULL, masked_count INTEGER NOT NULL, total_weight REAL NOT NULL,
                records_json TEXT NOT NULL, model_state_json TEXT NOT NULL, status TEXT NOT NULL,
                created_at_epoch INTEGER NOT NULL,
                FOREIGN KEY (rule_version) REFERENCES calibration_versions(version_id)
            );
            CREATE INDEX IF NOT EXISTS idx_voyage_status ON voyage_commits (voyage_id, status, rule_version);
            CREATE TABLE IF NOT EXISTS ledger_audit_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL,
                rule_version TEXT NOT NULL, voyage_id TEXT, detail_json TEXT NOT NULL,
                created_at_epoch INTEGER NOT NULL
            );
            """
        )

    def _log_event(
        self, event_type: str, rule_version: str, voyage_id: str | None, detail: dict[str, Any], now: int
    ) -> None:
        self._conn.execute(
            "INSERT INTO ledger_audit_events (event_type, rule_version, voyage_id, detail_json, created_at_epoch) "
            "VALUES (?, ?, ?, ?, ?)",
            (event_type, rule_version, voyage_id, json.dumps(detail, sort_keys=True), now),
        )

    def _ensure_default_version(
        self, version_id: str, brine_offset_c: float, compressor_gain: float, ambient_coeff: float
    ) -> None:
        with self._lock:
            if self._conn.execute("SELECT version_id FROM calibration_versions LIMIT 1").fetchone() is not None:
                return
            now = int(time.time())
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT INTO calibration_versions (version_id, seq_order, parent_version, brine_offset_c, "
                    "compressor_gain, ambient_coeff, lock_rev, is_active, created_at_epoch) "
                    "VALUES (?, 1, NULL, ?, ?, ?, 1, 1, ?)",
                    (version_id, brine_offset_c, compressor_gain, ambient_coeff, now),
                )
                self._log_event("VERSION_PUBLISH", version_id, None, {"initial": True}, now)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        """Close the underlying SQLite connection cleanly."""
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        """Return active SQLite journal mode (e.g. 'wal' or 'memory')."""
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else ""

    @staticmethod
    def _row_to_version(row: sqlite3.Row) -> CalibrationVersionRecord:
        return CalibrationVersionRecord(
            version_id=str(row["version_id"]), seq_order=int(row["seq_order"]),
            parent_version=row["parent_version"], brine_offset_c=float(row["brine_offset_c"]),
            compressor_gain=float(row["compressor_gain"]), ambient_coeff=float(row["ambient_coeff"]),
            lock_rev=int(row["lock_rev"]), is_active=bool(row["is_active"]),
            created_at_epoch=int(row["created_at_epoch"]),
        )

    @staticmethod
    def _row_to_commit(row: sqlite3.Row) -> VoyageCommitRecord:
        return VoyageCommitRecord(
            commit_id=int(row["commit_id"]), idempotency_key=str(row["idempotency_key"]),
            voyage_id=str(row["voyage_id"]), rule_version=str(row["rule_version"]),
            shard_digest=str(row["shard_digest"]), active_count=int(row["active_count"]),
            masked_count=int(row["masked_count"]), total_weight=float(row["total_weight"]),
            records_payload=tuple(json.loads(row["records_json"])),
            model_state_dict=json.loads(row["model_state_json"]),
            status=str(row["status"]), created_at_epoch=int(row["created_at_epoch"]),
        )

    def _active_row_or_raise(self) -> CalibrationVersionRecord:
        row = self._conn.execute("SELECT * FROM calibration_versions WHERE is_active = 1 LIMIT 1").fetchone()
        if row is None:
            raise LedgerError("no active calibration version found")
        return self._row_to_version(row)

    def get_active_version(self) -> CalibrationVersionRecord:
        """Fetch the currently active fleet calibration rule record."""
        with self._lock:
            return self._active_row_or_raise()

    def get_version(self, version_id: str) -> CalibrationVersionRecord:
        """Fetch a specific calibration version record by version_id."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM calibration_versions WHERE version_id = ?", (version_id,)
            ).fetchone()
            if row is None:
                raise UnknownVersionError(f"calibration version {version_id!r} does not exist")
            return self._row_to_version(row)

    def publish_calibration_version(
        self,
        version_id: str,
        brine_offset_c: float,
        compressor_gain: float,
        ambient_coeff: float,
        expected_lock_rev: int,
        created_at_epoch: int | None = None,
    ) -> CalibrationVersionRecord:
        """Publish and activate a new calibration rule version under optimistic locking."""
        if not version_id or not version_id.strip():
            raise LedgerError("version_id must be non-empty")
        if compressor_gain <= 0.0:
            raise LedgerError("compressor_gain must be > 0")
        now = int(time.time()) if created_at_epoch is None else int(created_at_epoch)

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self._active_row_or_raise()
                if current.lock_rev != expected_lock_rev:
                    raise OptimisticLockConflictError(
                        f"expected_lock_rev={expected_lock_rev}, actual={current.lock_rev}"
                    )
                if self._conn.execute(
                    "SELECT 1 FROM calibration_versions WHERE version_id = ?", (version_id,)
                ).fetchone() is not None:
                    raise LedgerError(f"calibration version {version_id!r} already exists")

                max_seq = self._conn.execute("SELECT COALESCE(MAX(seq_order), 0) AS m FROM calibration_versions").fetchone()["m"]
                next_rev = current.lock_rev + 1
                self._conn.execute("UPDATE calibration_versions SET is_active = 0")
                self._conn.execute(
                    "INSERT INTO calibration_versions (version_id, seq_order, parent_version, brine_offset_c, "
                    "compressor_gain, ambient_coeff, lock_rev, is_active, created_at_epoch) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)",
                    (version_id, int(max_seq) + 1, current.version_id, float(brine_offset_c), float(compressor_gain), float(ambient_coeff), next_rev, now),
                )
                self._log_event("VERSION_PUBLISH", version_id, None, {"parent": current.version_id, "lock_rev": next_rev}, now)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self.get_version(version_id)

    def commit_voyage(
        self,
        idempotency_key: str,
        voyage_id: str,
        rule_version: str,
        expected_lock_rev: int,
        shard_digest: str,
        active_count: int,
        masked_count: int,
        total_weight: float,
        records_payload: Sequence[dict[str, Any]],
        model_state: CompressorModelState,
        created_at_epoch: int | None = None,
    ) -> CommitReceipt:
        """Persist a voyage shard commit with idempotency deduplication and lock guard."""
        if not idempotency_key:
            raise LedgerError("idempotency_key must be non-empty")
        now = int(time.time()) if created_at_epoch is None else int(created_at_epoch)

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM voyage_commits WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                active_ver = self._active_row_or_raise()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    return CommitReceipt(
                        commit_id=int(existing["commit_id"]), idempotency_key=idempotency_key,
                        voyage_id=str(existing["voyage_id"]), rule_version=str(existing["rule_version"]),
                        lock_rev=active_ver.lock_rev, deduplicated=True, shard_digest=str(existing["shard_digest"]),
                    )
                if active_ver.version_id != rule_version:
                    raise OptimisticLockConflictError(f"commit targets version {rule_version!r}, active is {active_ver.version_id!r}")
                if active_ver.lock_rev != expected_lock_rev:
                    raise OptimisticLockConflictError(f"expected_lock_rev={expected_lock_rev}, actual={active_ver.lock_rev}")

                next_rev = active_ver.lock_rev + 1
                cur = self._conn.execute(
                    "INSERT INTO voyage_commits (idempotency_key, voyage_id, rule_version, shard_digest, "
                    "active_count, masked_count, total_weight, records_json, model_state_json, status, created_at_epoch) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)",
                    (idempotency_key, voyage_id, rule_version, shard_digest, int(active_count), int(masked_count),
                     float(total_weight), json.dumps(list(records_payload), sort_keys=True), json.dumps(model_state.to_dict(), sort_keys=True), now),
                )
                commit_id = int(cur.lastrowid)
                self._conn.execute("UPDATE calibration_versions SET lock_rev = ? WHERE version_id = ?", (next_rev, active_ver.version_id))
                self._log_event("VOYAGE_COMMIT", rule_version, voyage_id, {"commit_id": commit_id, "lock_rev": next_rev}, now)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

            return CommitReceipt(
                commit_id=commit_id, idempotency_key=idempotency_key, voyage_id=voyage_id,
                rule_version=rule_version, lock_rev=next_rev, deduplicated=False, shard_digest=shard_digest,
            )

    def retract_voyage(
        self,
        voyage_id: str,
        expected_lock_rev: int,
        reason: str = "late_shard_retraction",
        created_at_epoch: int | None = None,
    ) -> tuple[int, list[VoyageCommitRecord]]:
        """Mark active commits for voyage_id as RETRACTED and return remaining active commits."""
        now = int(time.time()) if created_at_epoch is None else int(created_at_epoch)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active_ver = self._active_row_or_raise()
                if active_ver.lock_rev != expected_lock_rev:
                    raise OptimisticLockConflictError(f"expected_lock_rev={expected_lock_rev}, actual={active_ver.lock_rev}")
                cur = self._conn.execute(
                    "UPDATE voyage_commits SET status = 'RETRACTED' WHERE voyage_id = ? AND rule_version = ? AND status = 'ACTIVE'",
                    (voyage_id, active_ver.version_id),
                )
                if cur.rowcount == 0:
                    raise VoyageNotFoundError(f"no ACTIVE commits found for voyage {voyage_id!r} under {active_ver.version_id!r}")
                next_rev = active_ver.lock_rev + 1
                self._conn.execute("UPDATE calibration_versions SET lock_rev = ? WHERE version_id = ?", (next_rev, active_ver.version_id))
                self._log_event("VOYAGE_RETRACT", active_ver.version_id, voyage_id, {"reason": reason, "retracted_rows": cur.rowcount}, now)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return next_rev, self.list_active_commits(active_ver.version_id)

    def rollback_to_version(
        self,
        target_version: str,
        expected_lock_rev: int,
        reason: str = "calibration_rollback",
        created_at_epoch: int | None = None,
    ) -> RollbackResult:
        """Roll back active calibration version and isolate commits from superseded versions."""
        now = int(time.time()) if created_at_epoch is None else int(created_at_epoch)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active_ver = self._active_row_or_raise()
                if active_ver.lock_rev != expected_lock_rev:
                    raise OptimisticLockConflictError(f"expected_lock_rev={expected_lock_rev}, actual={active_ver.lock_rev}")
                target_row = self._conn.execute("SELECT * FROM calibration_versions WHERE version_id = ?", (target_version,)).fetchone()
                if target_row is None:
                    raise UnknownVersionError(f"target version {target_version!r} does not exist")
                target = self._row_to_version(target_row)

                superseded_rows = self._conn.execute("SELECT version_id FROM calibration_versions WHERE seq_order > ?", (target.seq_order,)).fetchall()
                invalidated_versions = tuple(sorted(str(r["version_id"]) for r in superseded_rows))
                rolled_back_voyages: tuple[str, ...] = ()
                if invalidated_versions:
                    placeholders = ",".join("?" for _ in invalidated_versions)
                    rb_rows = self._conn.execute(
                        f"SELECT DISTINCT voyage_id FROM voyage_commits WHERE rule_version IN ({placeholders}) AND status = 'ACTIVE'",
                        invalidated_versions,
                    ).fetchall()
                    rolled_back_voyages = tuple(sorted(str(r["voyage_id"]) for r in rb_rows))
                    self._conn.execute(
                        f"UPDATE voyage_commits SET status = 'ROLLED_BACK' WHERE rule_version IN ({placeholders}) AND status = 'ACTIVE'",
                        invalidated_versions,
                    )

                next_rev = active_ver.lock_rev + 1
                self._conn.execute("UPDATE calibration_versions SET is_active = 0")
                self._conn.execute("UPDATE calibration_versions SET is_active = 1, lock_rev = ? WHERE version_id = ?", (next_rev, target.version_id))
                self._log_event(
                    "VERSION_ROLLBACK", target.version_id, None,
                    {"reason": reason, "invalidated_versions": list(invalidated_versions), "rolled_back_voyages": list(rolled_back_voyages)}, now,
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

            updated_target = self.get_version(target.version_id)
            retained = self.list_active_commits(target.version_id)
            return RollbackResult(
                target_version=updated_target, invalidated_versions=invalidated_versions,
                rolled_back_voyages=rolled_back_voyages, retained_active_commits=len(retained),
            )

    def list_active_commits(self, rule_version: str | None = None) -> list[VoyageCommitRecord]:
        """List all ACTIVE voyage commits for the target or active calibration version."""
        with self._lock:
            ver = rule_version or self._active_row_or_raise().version_id
            rows = self._conn.execute(
                "SELECT * FROM voyage_commits WHERE rule_version = ? AND status = 'ACTIVE' ORDER BY commit_id ASC",
                (ver,),
            ).fetchall()
            return [self._row_to_commit(row) for row in rows]

    def list_audit_events(self) -> list[dict[str, Any]]:
        """Return ordered WAL ledger audit trail entries."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM ledger_audit_events ORDER BY event_id ASC").fetchall()
            return [
                {
                    "event_id": int(row["event_id"]), "event_type": str(row["event_type"]),
                    "rule_version": str(row["rule_version"]), "voyage_id": row["voyage_id"],
                    "detail": json.loads(row["detail_json"]), "created_at_epoch": int(row["created_at_epoch"]),
                }
                for row in rows
            ]
