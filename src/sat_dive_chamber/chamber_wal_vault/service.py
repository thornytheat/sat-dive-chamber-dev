"""SQLite WAL vault with BEGIN IMMEDIATE concurrency, idempotency, and rollback."""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any

from sat_dive_chamber.chamber_wal_vault.contracts import (
    CommitEnvelope,
    RollbackResult,
    ToxHoldRecord,
    VersionConflictError,
    VersionSnapshot,
)
from sat_dive_chamber.deco_rank_accum.contracts import DEFAULT_WEIGHTS
from sat_dive_chamber.habitat_bay_reduce.contracts import ReducedChamberRanking
from sat_dive_chamber.oxygen_tox_guard.contracts import ToxScreenReport


class ChamberWalVaultService:
    """Persist chamber ranking checkpoints, bell commits, and toxicity holds."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(
            db_path,
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    @property
    def db_path(self) -> str:
        """Return configured SQLite database path."""
        return self._db_path

    def close(self) -> None:
        """Close underlying SQLite connection."""
        self._conn.close()

    def _init_schema(self) -> None:
        """Enable WAL pragmas and initialize ledger tables."""
        cur = self._conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chamber_versions (
                version_id INTEGER PRIMARY KEY,
                table_version INTEGER NOT NULL,
                step_index INTEGER NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                dive_shift_id TEXT NOT NULL,
                active_count INTEGER NOT NULL,
                global_scaled_score TEXT NOT NULL,
                global_scaled_weight TEXT NOT NULL,
                global_mean_score REAL NOT NULL,
                dyadic_digest TEXT NOT NULL,
                ranked_bays_json TEXT NOT NULL,
                weights_json TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                created_ts INTEGER NOT NULL
            );
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS bell_commits (
                commit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                version_id INTEGER NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                dive_shift_id TEXT NOT NULL,
                table_version INTEGER NOT NULL,
                active_count INTEGER NOT NULL,
                dyadic_digest TEXT NOT NULL,
                retracted INTEGER NOT NULL DEFAULT 0,
                created_ts INTEGER NOT NULL,
                FOREIGN KEY(version_id) REFERENCES chamber_versions(version_id)
            );
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS tox_holds (
                hold_id INTEGER PRIMARY KEY AUTOINCREMENT,
                version_id INTEGER NOT NULL,
                habitat_bay TEXT NOT NULL,
                status TEXT NOT NULL,
                risk_score REAL NOT NULL,
                reason TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY(version_id) REFERENCES chamber_versions(version_id)
            );
            """
        )

    def _row_to_snapshot(
        self,
        row: sqlite3.Row,
        idempotent_replay: bool = False,
    ) -> VersionSnapshot:
        """Convert SQLite row into immutable VersionSnapshot."""
        ranked = tuple(json.loads(row["ranked_bays_json"]))
        weights_raw = json.loads(row["weights_json"])
        weights = (
            float(weights_raw[0]),
            float(weights_raw[1]),
            float(weights_raw[2]),
            float(weights_raw[3]),
        )
        return VersionSnapshot(
            version_id=int(row["version_id"]),
            table_version=int(row["table_version"]),
            step_index=int(row["step_index"]),
            idempotency_key=str(row["idempotency_key"]),
            dive_shift_id=str(row["dive_shift_id"]),
            active_count=int(row["active_count"]),
            global_scaled_score=int(row["global_scaled_score"]),
            global_scaled_weight=int(row["global_scaled_weight"]),
            global_mean_score=float(row["global_mean_score"]),
            dyadic_digest=str(row["dyadic_digest"]),
            ranked_bays=ranked,
            weights=weights,
            status=str(row["status"]),
            idempotent_replay=idempotent_replay,
        )

    def current_version(self) -> int:
        """Return latest active version_id (0 if vault is empty)."""
        row = self._conn.execute(
            "SELECT COALESCE(MAX(version_id), 0) AS head FROM chamber_versions WHERE status='ACTIVE';"
        ).fetchone()
        return int(row["head"]) if row is not None else 0

    def get_snapshot(self, version_id: int | None = None) -> VersionSnapshot | None:
        """Fetch active head snapshot or a specific version snapshot."""
        if version_id is None:
            row = self._conn.execute(
                "SELECT * FROM chamber_versions WHERE status='ACTIVE' ORDER BY version_id DESC LIMIT 1;"
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT * FROM chamber_versions WHERE version_id = ?;",
                (version_id,),
            ).fetchone()
        return self._row_to_snapshot(row) if row is not None else None

    def list_versions(self, include_rolled_back: bool = True) -> tuple[VersionSnapshot, ...]:
        """List stored chamber version snapshots in ascending version order."""
        if include_rolled_back:
            rows = self._conn.execute(
                "SELECT * FROM chamber_versions ORDER BY version_id ASC;"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM chamber_versions WHERE status='ACTIVE' ORDER BY version_id ASC;"
            ).fetchall()
        return tuple(self._row_to_snapshot(r) for r in rows)

    def list_tox_holds(self, active_only: bool = True) -> tuple[ToxHoldRecord, ...]:
        """Return quarantined/attenuated bay hold entries."""
        if active_only:
            rows = self._conn.execute(
                "SELECT * FROM tox_holds WHERE active = 1 ORDER BY hold_id ASC;"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM tox_holds ORDER BY hold_id ASC;"
            ).fetchall()
        return tuple(
            ToxHoldRecord(
                hold_id=int(r["hold_id"]),
                version_id=int(r["version_id"]),
                habitat_bay=str(r["habitat_bay"]),
                status=str(r["status"]),
                risk_score=float(r["risk_score"]),
                reason=str(r["reason"]),
                active=bool(r["active"]),
            )
            for r in rows
        )

    def build_envelope(
        self,
        idempotency_key: str,
        dive_shift_id: str,
        expected_version: int,
        table_version: int,
        step_index: int,
        ranking: ReducedChamberRanking,
        weights: tuple[float, float, float, float],
        tox_report: ToxScreenReport,
    ) -> CommitEnvelope:
        """Assemble a CommitEnvelope from reduction, accumulator, and guard outputs."""
        ranked_dicts: list[dict[str, Any]] = [
            {
                "rank": entry.rank,
                "habitat_bay": entry.habitat_bay,
                "active_count": entry.active_count,
                "mean_score": entry.mean_score,
            }
            for entry in ranking.ranked_bays
        ]
        holds: list[dict[str, Any]] = []
        for bay in sorted(tox_report.assessments):
            item = tox_report.assessments[bay]
            if item.status in {"QUARANTINED", "ATTENUATED"}:
                holds.append(
                    {
                        "habitat_bay": item.habitat_bay,
                        "status": item.status,
                        "risk_score": item.normalized_risk,
                        "reason": item.reason,
                    }
                )
        return CommitEnvelope(
            idempotency_key=idempotency_key,
            dive_shift_id=dive_shift_id,
            expected_version=expected_version,
            table_version=table_version,
            step_index=step_index,
            active_count=ranking.total_active_count,
            global_scaled_score=ranking.global_scaled_weighted_score,
            global_scaled_weight=ranking.global_scaled_weight_sum,
            global_mean_score=ranking.global_mean_score,
            dyadic_digest=ranking.dyadic_digest,
            ranked_bays=tuple(ranked_dicts),
            weights=weights,
            tox_holds=tuple(holds),
        )

    def commit_shift(self, envelope: CommitEnvelope) -> VersionSnapshot:
        """Persist a new version using BEGIN IMMEDIATE optimistic version check."""
        now_ts = int(time.time())
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            existing = cur.execute(
                "SELECT * FROM chamber_versions WHERE idempotency_key = ?;",
                (envelope.idempotency_key,),
            ).fetchone()
            if existing is not None:
                cur.execute("COMMIT;")
                return self._row_to_snapshot(existing, idempotent_replay=True)

            head_row = cur.execute(
                "SELECT COALESCE(MAX(version_id), 0) AS head FROM chamber_versions WHERE status='ACTIVE';"
            ).fetchone()
            head_ver = int(head_row["head"]) if head_row is not None else 0
            if envelope.expected_version != head_ver:
                raise VersionConflictError(
                    f"Optimistic concurrency conflict: expected version {envelope.expected_version}, "
                    f"active head is {head_ver}"
                )

            max_row = cur.execute(
                "SELECT COALESCE(MAX(version_id), 0) AS max_id FROM chamber_versions;"
            ).fetchone()
            next_ver = (int(max_row["max_id"]) if max_row is not None else 0) + 1

            cur.execute(
                """
                INSERT INTO chamber_versions (
                    version_id, table_version, step_index, idempotency_key, dive_shift_id,
                    active_count, global_scaled_score, global_scaled_weight,
                    global_mean_score, dyadic_digest, ranked_bays_json, weights_json,
                    status, created_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?);
                """,
                (
                    next_ver,
                    envelope.table_version,
                    envelope.step_index,
                    envelope.idempotency_key,
                    envelope.dive_shift_id,
                    envelope.active_count,
                    str(envelope.global_scaled_score),
                    str(envelope.global_scaled_weight),
                    envelope.global_mean_score,
                    envelope.dyadic_digest,
                    json.dumps(list(envelope.ranked_bays), separators=(",", ":")),
                    json.dumps(list(envelope.weights), separators=(",", ":")),
                    now_ts,
                ),
            )
            cur.execute(
                """
                INSERT INTO bell_commits (
                    version_id, idempotency_key, dive_shift_id, table_version,
                    active_count, dyadic_digest, retracted, created_ts
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?);
                """,
                (
                    next_ver,
                    envelope.idempotency_key,
                    envelope.dive_shift_id,
                    envelope.table_version,
                    envelope.active_count,
                    envelope.dyadic_digest,
                    now_ts,
                ),
            )
            for hold in envelope.tox_holds:
                cur.execute(
                    """
                    INSERT INTO tox_holds (
                        version_id, habitat_bay, status, risk_score, reason, active
                    ) VALUES (?, ?, ?, ?, ?, 1);
                    """,
                    (
                        next_ver,
                        str(hold["habitat_bay"]),
                        str(hold["status"]),
                        float(hold["risk_score"]),
                        str(hold["reason"]),
                    ),
                )
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

        snap = self.get_snapshot(next_ver)
        assert snap is not None
        return snap

    def rollback_to_version(self, target_version: int) -> RollbackResult:
        """Roll back all active versions newer than target_version atomically."""
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            head_row = cur.execute(
                "SELECT COALESCE(MAX(version_id), 0) AS head FROM chamber_versions WHERE status='ACTIVE';"
            ).fetchone()
            prev_ver = int(head_row["head"]) if head_row is not None else 0
            if target_version < 0 or target_version > prev_ver:
                raise ValueError(
                    f"Invalid target_version={target_version}; active head is {prev_ver}"
                )

            purged_rows = cur.execute(
                """
                SELECT idempotency_key FROM chamber_versions
                WHERE version_id > ? AND status = 'ACTIVE'
                ORDER BY version_id ASC;
                """,
                (target_version,),
            ).fetchall()
            purged_keys = tuple(str(r["idempotency_key"]) for r in purged_rows)

            cur.execute(
                "UPDATE chamber_versions SET status = 'ROLLED_BACK' WHERE version_id > ?;",
                (target_version,),
            )
            cur.execute(
                "UPDATE bell_commits SET retracted = 1 WHERE version_id > ?;",
                (target_version,),
            )
            hold_res = cur.execute(
                "UPDATE tox_holds SET active = 0 WHERE version_id > ? AND active = 1;",
                (target_version,),
            )
            released_holds = int(hold_res.rowcount or 0)

            target_row = None
            if target_version > 0:
                target_row = cur.execute(
                    "SELECT * FROM chamber_versions WHERE version_id = ?;",
                    (target_version,),
                ).fetchone()
                if target_row is None:
                    raise ValueError(f"target_version {target_version} does not exist")
                cur.execute(
                    "UPDATE chamber_versions SET status = 'ACTIVE' WHERE version_id = ?;",
                    (target_version,),
                )
            cur.execute("COMMIT;")
        except Exception:
            cur.execute("ROLLBACK;")
            raise

        if target_row is None:
            return RollbackResult(
                previous_version=prev_ver,
                restored_version=0,
                restored_table_version=1,
                restored_step_index=0,
                restored_weights=DEFAULT_WEIGHTS,
                restored_digest="",
                purged_commits=purged_keys,
                released_holds=released_holds,
            )
        restored = self._row_to_snapshot(target_row)
        return RollbackResult(
            previous_version=prev_ver,
            restored_version=restored.version_id,
            restored_table_version=restored.table_version,
            restored_step_index=restored.step_index,
            restored_weights=restored.weights,
            restored_digest=restored.dyadic_digest,
            purged_commits=purged_keys,
            released_holds=released_holds,
        )

    def retract_shift(self, dive_shift_id: str) -> RollbackResult:
        """Retract a late-invalidated dive shift by rolling back before its version."""
        row = self._conn.execute(
            """
            SELECT MIN(version_id) AS first_ver FROM bell_commits
            WHERE dive_shift_id = ? AND retracted = 0;
            """,
            (dive_shift_id,),
        ).fetchone()
        if row is None or row["first_ver"] is None:
            raise ValueError(f"Active bell commit not found for shift {dive_shift_id}")
        target_ver = max(0, int(row["first_ver"]) - 1)
        return self.rollback_to_version(target_ver)
