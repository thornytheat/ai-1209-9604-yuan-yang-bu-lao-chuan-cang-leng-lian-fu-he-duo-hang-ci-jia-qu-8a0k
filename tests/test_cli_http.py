"""Unit tests for CLI commands and standard-library HTTP API router/server."""

import contextlib
import io
import json
import threading
import unittest
import urllib.error
import urllib.request

from trawler_reefer_align.cli import main as cli_main
from trawler_reefer_align.cli import run_demo, run_fault_replay
from trawler_reefer_align.coordinator import FleetRegressionCoordinator
from trawler_reefer_align.hold_reconcile_bench import HoldReconcileBench
from trawler_reefer_align.http_api import ReeferHttpRouter, create_http_server


class TestCliAndHttp(unittest.TestCase):
    def test_cli_demo_and_fault_replay_succeed(self) -> None:
        demo_out = run_demo(":memory:")
        self.assertTrue(demo_out["parity_passed"])
        self.assertEqual(demo_out["rolled_back_to"], "cal-v1")

        fault_out = run_fault_replay(":memory:")
        self.assertTrue(fault_out["all_fault_guards_passed"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["bench", "--items", "30"])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(buf.getvalue())["parity"]["passed"])

    def test_http_healthz_routes_state_and_404_json(self) -> None:
        coord = FleetRegressionCoordinator(":memory:")
        router = ReeferHttpRouter(coord)
        try:
            code, health = router.handle_request("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = router.handle_request("GET", "/routes")
            self.assertEqual(code, 200)
            self.assertGreaterEqual(len(routes["routes"]), 5)

            code, parity = router.handle_request("GET", "/api/reconcile/parity")
            self.assertEqual(code, 200)
            self.assertTrue(parity["passed"])

            code, missing = router.handle_request("GET", "/api/unknown/endpoint")
            self.assertEqual(code, 404)
            self.assertEqual(missing["error"], "route_not_found")
        finally:
            coord.close()

    def test_http_commit_idempotency_and_retract_flow(self) -> None:
        coord = FleetRegressionCoordinator(":memory:")
        router = ReeferHttpRouter(coord)
        frames = [f.to_dict() for f in HoldReconcileBench.generate_fleet_frames(10, seed=5)]
        try:
            body = json.dumps(
                {
                    "voyage_id": "VY-HTTP-1",
                    "idempotency_key": "http-k1",
                    "expected_lock_rev": 1,
                    "frames": frames,
                }
            ).encode("utf-8")
            code, res = router.handle_request("POST", "/api/voyages/commit", body)
            self.assertEqual(code, 200)
            self.assertFalse(res["receipt"]["deduplicated"])

            # Idempotent retry
            code, res2 = router.handle_request("POST", "/api/voyages/commit", body)
            self.assertEqual(code, 200)
            self.assertTrue(res2["receipt"]["deduplicated"])

            # Retract
            retract_body = json.dumps({"voyage_id": "VY-HTTP-1", "expected_lock_rev": 2}).encode("utf-8")
            code, r_res = router.handle_request("POST", "/api/voyages/retract", retract_body)
            self.assertEqual(code, 200)
            self.assertEqual(r_res["model_state"]["step_index"], 0)
        finally:
            coord.close()

    def test_http_rejects_malformed_json_nan_and_lock_conflict(self) -> None:
        coord = FleetRegressionCoordinator(":memory:")
        router = ReeferHttpRouter(coord)
        try:
            code, err_json = router.handle_request("POST", "/api/voyages/commit", b"{bad")
            self.assertEqual(code, 400)
            self.assertEqual(err_json["error"], "validation_error")

            bad_frame = HoldReconcileBench.generate_fleet_frames(1, seed=1)[0].to_dict()
            bad_frame["brine_temp_c"] = "not-a-number"
            bad_body = json.dumps(
                {"voyage_id": "VY-BAD", "idempotency_key": "k-bad", "frames": [bad_frame]}
            ).encode("utf-8")
            code, err_val = router.handle_request("POST", "/api/voyages/commit", bad_body)
            self.assertEqual(code, 400)

            good_frame = HoldReconcileBench.generate_fleet_frames(2, seed=2)
            conflict_body = json.dumps(
                {
                    "voyage_id": "VY-CONF",
                    "idempotency_key": "k-conf",
                    "expected_lock_rev": 99,
                    "frames": [f.to_dict() for f in good_frame],
                }
            ).encode("utf-8")
            code, err_conf = router.handle_request("POST", "/api/voyages/commit", conflict_body)
            self.assertEqual(code, 409)
            self.assertEqual(err_conf["error"], "optimistic_lock_conflict")
        finally:
            coord.close()

    def test_http_rollback_endpoint_handles_valid_and_unknown_versions(self) -> None:
        coord = FleetRegressionCoordinator(":memory:")
        router = ReeferHttpRouter(coord)
        try:
            coord.publish_calibration_version("cal-v2", -58.0, 1.1, 0.35)
            rb_body = json.dumps({"target_version": "cal-v1"}).encode("utf-8")
            code, rb_res = router.handle_request("POST", "/api/calibration/rollback", rb_body)
            self.assertEqual(code, 200)
            self.assertEqual(rb_res["target_version"]["version_id"], "cal-v1")

            unk_body = json.dumps({"target_version": "cal-v404"}).encode("utf-8")
            code, unk_res = router.handle_request("POST", "/api/calibration/rollback", unk_body)
            self.assertEqual(code, 404)
            self.assertEqual(unk_res["error"], "unknown_version")
        finally:
            coord.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        coord = FleetRegressionCoordinator(":memory:")
        server = create_http_server("127.0.0.1", 0, coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")

            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/does-not-exist", timeout=2)
                self.fail("expected 404 HTTPError")
            except urllib.error.HTTPError as exc:
                self.assertEqual(exc.code, 404)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            coord.close()


if __name__ == "__main__":
    unittest.main()
