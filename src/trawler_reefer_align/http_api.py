"""Standard-library ThreadingHTTPServer REST API for trawler_reefer_align."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from trawler_reefer_align.coordinator import FleetRegressionCoordinator
from trawler_reefer_align.fleet_load_summary import ResourceBudgetExceededError
from trawler_reefer_align.fleet_wal_store import (
    LedgerError,
    OptimisticLockConflictError,
    UnknownVersionError,
    VoyageNotFoundError,
)
from trawler_reefer_align.voyage_hold_ingest import (
    IngestValidationError,
    VoyageWindowPolicy,
)


ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active version probe"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP endpoints"},
    {"method": "GET", "path": "/api/calibration/state", "summary": "Active calibration and model state"},
    {"method": "GET", "path": "/api/reconcile/parity", "summary": "Four-mode shard parity check"},
    {"method": "GET", "path": "/api/fleet/load-summary", "summary": "Auditable fleet load summary reconciled with the WAL ledger"},
    {"method": "POST", "path": "/api/voyages/commit", "summary": "Commit voyage hold telemetry shard"},
    {"method": "POST", "path": "/api/voyages/retract", "summary": "Retract late or faulty voyage shard"},
    {"method": "POST", "path": "/api/calibration/rollback", "summary": "Roll back calibration rule version"},
)


class ReeferHttpRouter:
    """Stateless JSON request dispatcher backed by FleetRegressionCoordinator."""

    def __init__(self, coordinator: FleetRegressionCoordinator) -> None:
        self._coord = coordinator

    @staticmethod
    def _parse_json(body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            return {}
        try:
            payload = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON payload: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("JSON request body must be an object")
        return payload

    def handle_request(
        self, method: str, raw_path: str, body_bytes: bytes = b""
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch HTTP method and path to coordinator actions."""
        parsed = urlparse(raw_path)
        path = parsed.path
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            state = self._coord.get_state_summary()
            return 200, {
                "status": "ok",
                "service": "trawler_reefer_align",
                "active_version": state["active_version"]["version_id"],
                "lock_rev": state["active_version"]["lock_rev"],
            }

        if upper_method == "GET" and path == "/routes":
            return 200, {"routes": list(ROUTES)}

        if upper_method == "GET" and path == "/api/calibration/state":
            return 200, self._coord.get_state_summary()

        if upper_method == "GET" and path == "/api/reconcile/parity":
            return 200, self._coord.run_parity_check(item_count=80)

        if upper_method == "GET" and path == "/api/fleet/load-summary":
            try:
                summary = self._coord.build_fleet_load_summary()
            except ResourceBudgetExceededError as exc:
                return 509, {"error": "resource_budget_exceeded", "detail": str(exc)}
            return 200, summary.to_dict()

        if upper_method == "POST" and path == "/api/voyages/commit":
            return self._handle_commit(body_bytes)

        if upper_method == "POST" and path == "/api/voyages/retract":
            return self._handle_retract(body_bytes)

        if upper_method == "POST" and path == "/api/calibration/rollback":
            return self._handle_rollback(body_bytes)

        return 404, {"error": "route_not_found", "method": upper_method, "path": path}

    def _handle_commit(self, body_bytes: bytes) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_json(body_bytes)
            voyage_id = str(payload.get("voyage_id", "")).strip()
            idempotency_key = str(payload.get("idempotency_key", "")).strip()
            frames = payload.get("frames")
            if not voyage_id or not idempotency_key or not isinstance(frames, list):
                return 400, {
                    "error": "invalid_request",
                    "detail": "voyage_id, idempotency_key, and frames list are required",
                }
            expected_rev = payload.get("expected_lock_rev")
            window_end = payload.get("window_end_sec")
            policy = (
                VoyageWindowPolicy(window_end_sec=int(window_end), reject_future=True)
                if window_end is not None
                else None
            )
            result = self._coord.submit_voyage_batch(
                voyage_id=voyage_id,
                frames=frames,
                idempotency_key=idempotency_key,
                expected_lock_rev=int(expected_rev) if expected_rev is not None else None,
                policy=policy,
            )
            return 200, result
        except OptimisticLockConflictError as exc:
            return 409, {"error": "optimistic_lock_conflict", "detail": str(exc)}
        except (IngestValidationError, ValueError, LedgerError) as exc:
            return 400, {"error": "validation_error", "detail": str(exc)}

    def _handle_retract(self, body_bytes: bytes) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_json(body_bytes)
            voyage_id = str(payload.get("voyage_id", "")).strip()
            if not voyage_id:
                return 400, {"error": "invalid_request", "detail": "voyage_id is required"}
            expected_rev = payload.get("expected_lock_rev")
            reason = str(payload.get("reason", "late_shard_retraction"))
            result = self._coord.retract_voyage(
                voyage_id=voyage_id,
                expected_lock_rev=int(expected_rev) if expected_rev is not None else None,
                reason=reason,
            )
            return 200, result
        except OptimisticLockConflictError as exc:
            return 409, {"error": "optimistic_lock_conflict", "detail": str(exc)}
        except VoyageNotFoundError as exc:
            return 404, {"error": "voyage_not_found", "detail": str(exc)}
        except (ValueError, LedgerError) as exc:
            return 400, {"error": "invalid_request", "detail": str(exc)}

    def _handle_rollback(self, body_bytes: bytes) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_json(body_bytes)
            target_version = str(payload.get("target_version", "")).strip()
            if not target_version:
                return 400, {"error": "invalid_request", "detail": "target_version is required"}
            expected_rev = payload.get("expected_lock_rev")
            reason = str(payload.get("reason", "calibration_rollback"))
            result = self._coord.rollback_to_version(
                target_version=target_version,
                expected_lock_rev=int(expected_rev) if expected_rev is not None else None,
                reason=reason,
            )
            return 200, result
        except OptimisticLockConflictError as exc:
            return 409, {"error": "optimistic_lock_conflict", "detail": str(exc)}
        except UnknownVersionError as exc:
            return 404, {"error": "unknown_version", "detail": str(exc)}
        except (ValueError, LedgerError) as exc:
            return 400, {"error": "invalid_request", "detail": str(exc)}


def create_http_server(
    host: str,
    port: int,
    coordinator: FleetRegressionCoordinator,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to host:port with ReeferHttpRouter."""
    router = ReeferHttpRouter(coordinator)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def _dispatch(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = router.handle_request(method, self.path, body)
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), _Handler)
