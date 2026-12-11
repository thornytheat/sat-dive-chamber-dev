"""Stdlib ThreadingHTTPServer API for saturation diving chamber assignment."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from sat_dive_chamber.chamber_wal_vault import VersionConflictError
from sat_dive_chamber.diver_bell_intake import BellRunRecord
from sat_dive_chamber.pipeline import ChamberAssignmentPipeline

ROUTES_SPEC: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active WAL head probe"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {
        "method": "POST",
        "path": "/api/v1/chamber/commit",
        "summary": "Screen, normalize, reduce, and commit a bell-run shift batch",
    },
    {
        "method": "GET",
        "path": "/api/v1/chamber/versions",
        "summary": "Inspect WAL chamber version snapshots and active toxicity holds",
    },
    {
        "method": "POST",
        "path": "/api/v1/chamber/rollback",
        "summary": "Roll back WAL vault and isolate downstream accumulators",
    },
    {
        "method": "POST",
        "path": "/api/v1/chamber/retract",
        "summary": "Retract a late-invalidated dive shift across reducer and vault",
    },
    {
        "method": "GET",
        "path": "/api/v1/chamber/handover",
        "summary": "Deadline-bounded, adjudicated handover view of chamber state",
    },
)


class ChamberHttpRouter:
    """Thread-safe pure-Python JSON router backed by ChamberAssignmentPipeline."""

    def __init__(self, pipeline: ChamberAssignmentPipeline) -> None:
        self._pipeline = pipeline
        self._lock = threading.Lock()

    @property
    def pipeline(self) -> ChamberAssignmentPipeline:
        """Return underlying chamber assignment pipeline."""
        return self._pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request and return (status_code, json_payload)."""
        path = urlparse(raw_path).path.rstrip("/") or "/"
        upper_method = method.upper()
        payload = body or {}

        # Handover is served outside the coarse router lock so a concurrent write
        # cannot starve the deadline-bounded query (see dispatch_handover).
        if upper_method == "GET" and path == "/api/v1/chamber/handover":
            return self.dispatch_handover(raw_path)

        with self._lock:
            if upper_method == "GET" and path == "/healthz":
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "service": "sat_dive_chamber",
                    "head_version": self._pipeline.vault.current_version(),
                    "table_version": self._pipeline.table_version,
                }

            if upper_method == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(ROUTES_SPEC)}

            if upper_method == "GET" and path == "/api/v1/chamber/versions":
                versions = self._pipeline.vault.list_versions(include_rolled_back=True)
                holds = self._pipeline.vault.list_tox_holds(active_only=True)
                return int(HTTPStatus.OK), {
                    "head_version": self._pipeline.vault.current_version(),
                    "table_version": self._pipeline.table_version,
                    "accumulator_weights": list(self._pipeline.accumulator_state.weights),
                    "versions": [
                        {
                            "version_id": v.version_id,
                            "table_version": v.table_version,
                            "step_index": v.step_index,
                            "dive_shift_id": v.dive_shift_id,
                            "idempotency_key": v.idempotency_key,
                            "active_count": v.active_count,
                            "global_mean_score": v.global_mean_score,
                            "dyadic_digest": v.dyadic_digest,
                            "ranked_bays": list(v.ranked_bays),
                            "status": v.status,
                        }
                        for v in versions
                    ],
                    "active_tox_holds": [
                        {
                            "hold_id": h.hold_id,
                            "version_id": h.version_id,
                            "habitat_bay": h.habitat_bay,
                            "status": h.status,
                            "risk_score": h.risk_score,
                            "reason": h.reason,
                        }
                        for h in holds
                    ],
                }

            if upper_method == "POST" and path == "/api/v1/chamber/commit":
                return self._handle_commit(payload)

            if upper_method == "POST" and path == "/api/v1/chamber/rollback":
                return self._handle_rollback(payload)

            if upper_method == "POST" and path == "/api/v1/chamber/retract":
                return self._handle_retract(payload)

            return int(HTTPStatus.NOT_FOUND), {
                "error": "route_not_found",
                "method": upper_method,
                "path": path,
            }

    def dispatch_handover(
        self,
        raw_path: str,
    ) -> tuple[int, dict[str, Any]]:
        """Serve the handover query outside the router lock.

        Handover is a bounded consistency read of the vault's materialized ledger
        row.  Running it without the router's coarse write lock lets a concurrent
        commit/retraction proceed while the query still returns within its deadline
        (or a 503 when the deadline cannot be met), instead of deadlocking behind the
        writer.  The vault read itself is atomic and cannot observe a half-applied
        retraction.
        """
        query = parse_qs(urlparse(raw_path).query)
        return self._handle_handover(query)

    def _handle_commit(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Validate commit request body and execute pipeline shift commit."""
        try:
            raw_records = payload["records"]
            if not isinstance(raw_records, list):
                raise ValueError("records must be a JSON array")
            records = [BellRunRecord.from_dict(item) for item in raw_records]
            dive_shift_id = str(payload["dive_shift_id"])
            idempotency_key = str(payload["idempotency_key"])
            cutoff_ts = int(payload["cutoff_ts"])
            expected_raw = payload.get("expected_version")
            expected_version = None if expected_raw is None else int(expected_raw)
            micro_raw = payload.get("micro_batch_size")
            micro_batch_size = None if micro_raw is None else int(micro_raw)
        except (KeyError, TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "invalid_payload", "detail": str(exc)}

        try:
            report = self._pipeline.commit_shift_batch(
                records=records,
                dive_shift_id=dive_shift_id,
                idempotency_key=idempotency_key,
                cutoff_ts=cutoff_ts,
                expected_version=expected_version,
                micro_batch_size=micro_batch_size,
            )
            return int(HTTPStatus.OK), report.to_dict()
        except VersionConflictError as exc:
            return int(HTTPStatus.CONFLICT), {"error": "version_conflict", "detail": str(exc)}

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Validate and execute WAL rollback + accumulator isolation."""
        try:
            target_version = int(payload["target_version"])
            rb = self._pipeline.rollback_to_version(target_version)
            return int(HTTPStatus.OK), {
                "previous_version": rb.previous_version,
                "restored_version": rb.restored_version,
                "restored_table_version": rb.restored_table_version,
                "restored_step_index": rb.restored_step_index,
                "restored_weights": list(rb.restored_weights),
                "restored_digest": rb.restored_digest,
                "purged_commits": list(rb.purged_commits),
                "released_holds": rb.released_holds,
            }
        except (KeyError, TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "rollback_failed", "detail": str(exc)}

    def _handle_handover(
        self, query: dict[str, list[str]]
    ) -> tuple[int, dict[str, Any]]:
        """Validate deadline/adjudication query params and return a handover view."""
        try:
            deadline_raw = query.get("deadline_ms", ["50"])[0]
            deadline_ms = float(deadline_raw)
            if deadline_ms < 0:
                raise ValueError("deadline_ms must be >= 0")
            gen_raw = query.get("expected_generation", [None])[0]
            expected_generation = None if gen_raw in (None, "") else int(gen_raw)
        except (TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {
                "error": "invalid_handover_query",
                "detail": str(exc),
            }

        snap = self._pipeline.handover_query(
            deadline_ms=deadline_ms,
            expected_generation=expected_generation,
        )
        if not snap.usable:
            # 503: no trustworthy view within the deadline; caller must retry or fail
            # over rather than schedule the next shift from a stale snapshot.
            return int(HTTPStatus.SERVICE_UNAVAILABLE), snap.to_dict()
        return int(HTTPStatus.OK), snap.to_dict()

    def _handle_retract(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Validate and execute late-bell shift retraction."""
        try:
            dive_shift_id = str(payload["dive_shift_id"])
            result = self._pipeline.retract_late_shift(dive_shift_id)
            return int(HTTPStatus.OK), result
        except (KeyError, TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "retract_failed", "detail": str(exc)}


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: str = ":memory:",
    table_version: int = 3,
) -> tuple[ThreadingHTTPServer, ChamberHttpRouter]:
    """Instantiate a ThreadingHTTPServer bound to a ChamberHttpRouter."""
    pipeline = ChamberAssignmentPipeline(db_path=db_path, table_version=table_version)
    router = ChamberHttpRouter(pipeline)

    class _ChamberRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status_code, payload = router.dispatch("GET", self.path, None)
            self._send_json(status_code, payload)
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ValueError("Request body must be a JSON object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(
                    int(HTTPStatus.BAD_REQUEST),
                    {"error": "malformed_json", "detail": str(exc)},
                )
                return
            status_code, payload = router.dispatch("POST", self.path, parsed)
            self._send_json(status_code, payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), _ChamberRequestHandler)
    return server, router
