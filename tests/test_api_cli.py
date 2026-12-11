"""Unit tests for HTTP router, ephemeral localhost smoke test, and CLI subcommands."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from sat_dive_chamber.cli import main as cli_main
from sat_dive_chamber.http_api import ChamberHttpRouter, create_http_server
from sat_dive_chamber.pipeline import ChamberAssignmentPipeline


def _payload_records(shift_id: str, ppo2: float = 0.44) -> list[dict[str, object]]:
    return [
        {
            "dive_shift_id": shift_id,
            "bell_id": "BELL-STBD-01",
            "habitat_bay": "BAY-STBD-A",
            "crew_id": "DIV-01",
            "event_ts": 1733742100,
            "storage_depth_bar": 18.5,
            "ppo2_bar": ppo2,
            "bell_run_hours": 5.0,
            "cum_deco_hours": 15.0,
            "cns_load_pct": 25.0,
            "co2_scrub_ppm": 330.0,
            "chamber_slot_score": 0.85,
            "table_version": 3,
        },
        {
            "dive_shift_id": shift_id,
            "bell_id": "BELL-PORT-01",
            "habitat_bay": "BAY-PORT-A",
            "crew_id": "DIV-02",
            "event_ts": 1733742300,
            "storage_depth_bar": 20.1,
            "ppo2_bar": 0.46,
            "bell_run_hours": 5.3,
            "cum_deco_hours": 16.5,
            "cns_load_pct": 29.0,
            "co2_scrub_ppm": 360.0,
            "chamber_slot_score": 0.88,
            "table_version": 3,
        },
    ]


class TestApiAndCli(unittest.TestCase):
    """Verify HTTP router endpoints, live localhost smoke check, and CLI commands."""

    def test_router_healthz_routes_and_not_found(self) -> None:
        pipe = ChamberAssignmentPipeline(":memory:", table_version=3)
        router = ChamberHttpRouter(pipe)
        try:
            code, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/v1/chamber/commit", paths)
            self.assertIn("/api/v1/chamber/rollback", paths)
            self.assertIn("/api/v1/chamber/retract", paths)
            self.assertIn("/api/v1/chamber/handover", paths)

            code, missing = router.dispatch("GET", "/no-such-route")
            self.assertEqual(code, 404)
            self.assertEqual(missing["error"], "route_not_found")
        finally:
            pipe.close()

    def test_router_handover_route(self) -> None:
        pipe = ChamberAssignmentPipeline(":memory:", table_version=3)
        router = ChamberHttpRouter(pipe)
        try:
            code, body = router.dispatch("GET", "/api/v1/chamber/handover", None)
            self.assertEqual(code, 200)
            self.assertTrue(body["usable"])
            self.assertEqual(body["active_count"], 0)

            code, bad = router.dispatch("GET", "/api/v1/chamber/handover?deadline_ms=-1", None)
            self.assertEqual(code, 400)
            self.assertEqual(bad["error"], "invalid_handover_query")

            code, stale = router.dispatch(
                "GET",
                "/api/v1/chamber/handover?deadline_ms=50&expected_generation=7",
                None,
            )
            self.assertEqual(code, 200)
            self.assertTrue(stale["adjudicated"])
        finally:
            pipe.close()

    def test_router_commit_conflict_versions_rollback_and_retract(self) -> None:
        pipe = ChamberAssignmentPipeline(":memory:", table_version=3)
        router = ChamberHttpRouter(pipe)
        try:
            code, c1 = router.dispatch(
                "POST",
                "/api/v1/chamber/commit",
                {
                    "dive_shift_id": "SH-API-1",
                    "idempotency_key": "api-k1",
                    "cutoff_ts": 1733745600,
                    "expected_version": 0,
                    "records": _payload_records("SH-API-1"),
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(c1["version_id"], 1)

            # Optimistic conflict returns HTTP 409.
            code, conflict = router.dispatch(
                "POST",
                "/api/v1/chamber/commit",
                {
                    "dive_shift_id": "SH-API-BAD",
                    "idempotency_key": "api-k-conflict",
                    "cutoff_ts": 1733745600,
                    "expected_version": 0,
                    "records": _payload_records("SH-API-BAD"),
                },
            )
            self.assertEqual(code, 409)
            self.assertEqual(conflict["error"], "version_conflict")

            # Commit second shift, then retract via API.
            code, c2 = router.dispatch(
                "POST",
                "/api/v1/chamber/commit",
                {
                    "dive_shift_id": "SH-API-2",
                    "idempotency_key": "api-k2",
                    "cutoff_ts": 1733745600,
                    "expected_version": 1,
                    "records": _payload_records("SH-API-2", ppo2=0.92),
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(c2["version_id"], 2)

            code, versions = router.dispatch("GET", "/api/v1/chamber/versions")
            self.assertEqual(code, 200)
            self.assertEqual(versions["head_version"], 2)
            self.assertEqual(len(versions["active_tox_holds"]), 1)

            code, retract = router.dispatch(
                "POST",
                "/api/v1/chamber/retract",
                {"dive_shift_id": "SH-API-2"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(retract["restored_version"], 1)

            code, rb = router.dispatch(
                "POST",
                "/api/v1/chamber/rollback",
                {"target_version": 0},
            )
            self.assertEqual(code, 200)
            self.assertEqual(rb["restored_version"], 0)
        finally:
            pipe.close()

    def test_router_invalid_commit_payload_returns_400(self) -> None:
        pipe = ChamberAssignmentPipeline(":memory:", table_version=3)
        router = ChamberHttpRouter(pipe)
        try:
            code, err = router.dispatch("POST", "/api/v1/chamber/commit", {"records": "bad"})
            self.assertEqual(code, 400)
            self.assertEqual(err["error"], "invalid_payload")
        finally:
            pipe.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, router = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        thread.start()
        try:
            port = server.server_address[1]
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            router.pipeline.close()

    def test_cli_demo_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "demo")
        self.assertTrue(data["sample_parity_passed"])
        self.assertTrue(data["idempotent_replay_verified"])

    def test_cli_bench_outputs_throughput_p95_and_memory(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "20", "--batches", "2"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "bench")
        self.assertTrue(data["all_parity_passed"])
        self.assertGreater(data["throughput_items_per_sec"], 0.0)
        self.assertGreater(data["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_passes_all_faults(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "fault-replay")
        self.assertTrue(data["all_faults_passed"])
        self.assertTrue(data["fault_scenarios"]["optimistic_conflict_caught"])
        self.assertTrue(data["fault_scenarios"]["accumulator_isolated_after_retract"])


if __name__ == "__main__":
    unittest.main()
