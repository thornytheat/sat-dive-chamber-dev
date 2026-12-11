"""SQLite WAL vault with BEGIN IMMEDIATE concurrency, idempotency, and exact retraction.

The ledger persists one immutable ``chamber_versions`` row per committed bell-run
shift.  Each row carries the exact ``10^12`` integer bay aggregates *contributed by
that shift* plus the cumulative chamber summary as of that commit.  Two derived
structures make runtime behaviour restart-safe and cheap to query:

* ``ledger_state`` -- a single materialized row holding the adjudicated cumulative
  chamber summary, ranking weights, generation counter and active toxicity holds.
  Handover queries read exactly this row, so latency and peak memory stay O(1)
  regardless of how many bell shifts have been committed.
* exact per-shift aggregates -- retracting a shift subtracts only that shift's
  integers from the cumulative summary and deterministically replays the ranking
  weight schedule over the surviving shifts.  Retracting an early shift therefore
  never invalidates later shifts, and the post-retraction summary equals the
  ledger as if that shift had never been submitted.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any

from sat_dive_chamber.chamber_wal_vault.contracts import (
    CommitEnvelope,
    HandoverSnapshot,
    LedgerStateSnapshot,
    RollbackResult,
    ToxHoldRecord,
    VersionConflictError,
    VersionSnapshot,
)
from sat_dive_chamber.deco_rank_accum.contracts import AccumPolicy, DEFAULT_WEIGHTS
from sat_dive_chamber.deco_rank_accum.service import DecoRankAccumService
from sat_dive_chamber.habitat_bay_reduce.contracts import (
    BayAggregateState,
    ReducedChamberRanking,
)
from sat_dive_chamber.habitat_bay_reduce.service import HabitatBayReduceService
from sat_dive_chamber.oxygen_tox_guard.contracts import ToxScreenReport

_TOMBSTONE_SEP = "|retracted|"


def _bay_state_to_row(st: BayAggregateState) -> list[object]:
    """Serialize one bay aggregate into a compact fixed-scale integer row."""
    return [
        st.habitat_bay,
        int(st.active_count),
        int(st.scaled_weighted_score),
        int(st.scaled_weight_sum),
        int(st.scaled_raw_score_sum),
        int(st.scaled_grad_sums[0]),
        int(st.scaled_grad_sums[1]),
        int(st.scaled_grad_sums[2]),
        int(st.scaled_grad_sums[3]),
    ]


def _row_to_bay_state(row: list[object]) -> BayAggregateState:
    """Deserialize one compact aggregate row back into a BayAggregateState."""
    return BayAggregateState(
        habitat_bay=str(row[0]),
        active_count=int(row[1]),
        scaled_weighted_score=int(row[2]),
        scaled_weight_sum=int(row[3]),
        scaled_raw_score_sum=int(row[4]),
        scaled_grad_sums=(int(row[5]), int(row[6]), int(row[7]), int(row[8]),
        ),
    )


def _merge_bay_state_map(
    target: dict[str, BayAggregateState],
    incoming: dict[str, BayAggregateState],
) -> dict[str, BayAggregateState]:
    """Exact integer merge of two bay aggregate maps (order independent)."""
    merged = dict(target)
    for bay, st in incoming.items():
        cur = merged.get(bay)
        if cur is None:
            merged[bay] = st
            continue
        merged[bay] = BayAggregateState(
            habitat_bay=bay,
            active_count=cur.active_count + st.active_count,
            scaled_weighted_score=cur.scaled_weighted_score + st.scaled_weighted_score,
            scaled_weight_sum=cur.scaled_weight_sum + st.scaled_weight_sum,
            scaled_raw_score_sum=cur.scaled_raw_score_sum + st.scaled_raw_score_sum,
            scaled_grad_sums=(
                cur.scaled_grad_sums[0] + st.scaled_grad_sums[0],
                cur.scaled_grad_sums[1] + st.scaled_grad_sums[1],
                cur.scaled_grad_sums[2] + st.scaled_grad_sums[2],
                cur.scaled_grad_sums[3] + st.scaled_grad_sums[3],
            ),
        )
    return merged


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
        self._conn_lock = threading.RLock()
        self._reducer = HabitatBayReduceService()
        self._init_schema()

    @property
    def db_path(self) -> str:
        """Return configured SQLite database path."""
        return self._db_path

    def close(self) -> None:
        """Close underlying SQLite connection."""
        self._conn.close()

    # ------------------------------------------------------------------ schema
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
                created_ts INTEGER NOT NULL,
                shift_bay_states_json TEXT NOT NULL DEFAULT '[]',
                bay_assessments_json TEXT NOT NULL DEFAULT '[]'
            );
            """
        )
        self._ensure_column(
            "chamber_versions",
            "shift_bay_states_json",
            "TEXT NOT NULL DEFAULT '[]'",
        )
        self._ensure_column(
            "chamber_versions",
            "bay_assessments_json",
            "TEXT NOT NULL DEFAULT '[]'",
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
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS ledger_state (
                state_id INTEGER PRIMARY KEY CHECK (state_id = 1),
                generation INTEGER NOT NULL,
                head_version INTEGER NOT NULL,
                table_version INTEGER NOT NULL,
                step_index INTEGER NOT NULL,
                weights_json TEXT NOT NULL,
                active_count INTEGER NOT NULL,
                global_mean_score REAL NOT NULL,
                dyadic_digest TEXT NOT NULL,
                ranked_bays_json TEXT NOT NULL,
                aggregate_json TEXT NOT NULL,
                holds_json TEXT NOT NULL,
                bay_status_json TEXT NOT NULL DEFAULT '{}',
                updated_ts INTEGER NOT NULL
            );
            """
        )
        self._ensure_column("ledger_state", "bay_status_json", "TEXT NOT NULL DEFAULT '{}'")

    def _ensure_column(self, table: str, column: str, ddl: str) -> None:
        """Add a column to an existing table when running against a legacy database."""
        cols = {
            str(r["name"])
            for r in self._conn.execute(f"PRAGMA table_info({table});").fetchall()
        }
        if column not in cols:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl};")

    # --------------------------------------------------------------- serialization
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

    @staticmethod
    def serialize_bay_states(ranking: ReducedChamberRanking) -> str:
        """Serialize a shift-local reduction into compact integer rows."""
        rows = [
            _bay_state_to_row(ranking.bay_states[bay])
            for bay in sorted(ranking.bay_states)
        ]
        return json.dumps(rows, separators=(",", ":"))

    @staticmethod
    def deserialize_bay_states(raw: str | None) -> dict[str, BayAggregateState]:
        """Deserialize compact integer rows into an ordered bay aggregate map."""
        if not raw:
            return {}
        parsed = json.loads(raw)
        states: dict[str, BayAggregateState] = {}
        for row in parsed:
            st = _row_to_bay_state(row)
            states[st.habitat_bay] = st
        return states

    @staticmethod
    def _serialize_holds(holds: list[dict[str, object]]) -> str:
        return json.dumps(holds, separators=(",", ":"), sort_keys=True)

    # ------------------------------------------------------------------ reads
    def current_version(self) -> int:
        """Return latest active version_id (0 if the ledger has no active shift)."""
        row = self._conn.execute(
            "SELECT COALESCE(MAX(version_id), 0) AS head FROM chamber_versions "
            "WHERE status='ACTIVE';"
        ).fetchone()
        return int(row["head"]) if row is not None else 0

    def get_snapshot(self, version_id: int | None = None) -> VersionSnapshot | None:
        """Fetch active head snapshot or a specific version snapshot."""
        if version_id is None:
            row = self._conn.execute(
                "SELECT * FROM chamber_versions WHERE status='ACTIVE' "
                "ORDER BY version_id DESC LIMIT 1;"
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT * FROM chamber_versions WHERE version_id = ?;",
                (version_id,),
            ).fetchone()
        return self._row_to_snapshot(row) if row is not None else None

    def find_active_by_idempotency_key(self, key: str) -> VersionSnapshot | None:
        """Indexed lookup of an ACTIVE commit by idempotency key (replay fast path)."""
        row = self._conn.execute(
            "SELECT * FROM chamber_versions WHERE idempotency_key = ? AND status='ACTIVE';",
            (key,),
        ).fetchone()
        return self._row_to_snapshot(row, idempotent_replay=True) if row is not None else None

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

    def read_ledger_state(self) -> LedgerStateSnapshot | None:
        """Read the materialized ledger state used for restart recovery."""
        row = self._conn.execute("SELECT * FROM ledger_state WHERE state_id = 1;").fetchone()
        if row is None:
            return None
        weights_raw = json.loads(row["weights_json"])
        return LedgerStateSnapshot(
            generation=int(row["generation"]),
            head_version=int(row["head_version"]),
            table_version=int(row["table_version"]),
            step_index=int(row["step_index"]),
            weights=tuple(float(v) for v in weights_raw),  # type: ignore[arg-type]
            active_count=int(row["active_count"]),
            global_mean_score=float(row["global_mean_score"]),
            dyadic_digest=str(row["dyadic_digest"]),
            ranked_bays=tuple(json.loads(row["ranked_bays_json"])),
            aggregate_json=str(row["aggregate_json"]),
            holds_json=str(row["holds_json"]),
            bay_status_json=str(row["bay_status_json"]),
        )

    def ledger_bay_states(self) -> dict[str, BayAggregateState]:
        """Return the cumulative bay aggregate materialized in the ledger state."""
        state = self.read_ledger_state()
        if state is None:
            return {}
        return self.deserialize_bay_states(state.aggregate_json)

    # --------------------------------------------------------------- envelopes
    def build_envelope(self, **kwargs: Any) -> CommitEnvelope:
        """Assemble a CommitEnvelope from reduction, accumulator, and guard outputs."""
        ranking: ReducedChamberRanking = kwargs["ranking"]
        tox_report: ToxScreenReport = kwargs["tox_report"]
        shift_ranking: ReducedChamberRanking | None = kwargs.get("shift_ranking")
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
        shift_states = shift_ranking if shift_ranking is not None else ranking
        assessments = [
            {
                "habitat_bay": tox_report.assessments[bay].habitat_bay,
                "status": tox_report.assessments[bay].status,
                "risk_score": tox_report.assessments[bay].normalized_risk,
                "reason": tox_report.assessments[bay].reason,
            }
            for bay in sorted(tox_report.assessments)
        ]
        return CommitEnvelope(
            idempotency_key=kwargs["idempotency_key"],
            dive_shift_id=kwargs["dive_shift_id"],
            expected_version=kwargs["expected_version"],
            table_version=kwargs["table_version"],
            step_index=kwargs["step_index"],
            active_count=ranking.total_active_count,
            global_scaled_score=ranking.global_scaled_weighted_score,
            global_scaled_weight=ranking.global_scaled_weight_sum,
            global_mean_score=ranking.global_mean_score,
            dyadic_digest=ranking.dyadic_digest,
            ranked_bays=tuple(ranked_dicts),
            weights=kwargs["weights"],
            tox_holds=tuple(holds),
            bay_assessments=tuple(assessments),
            shift_bay_states=tuple(
                tuple(_bay_state_to_row(shift_states.bay_states[bay]))
                for bay in sorted(shift_states.bay_states)
            ),
        )

    # ----------------------------------------------------------------- writes
    def commit_shift(self, envelope: CommitEnvelope) -> VersionSnapshot:
        """Persist a shift and atomically refresh the materialized ledger state."""
        now_ts = int(time.time())
        with self._conn_lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                existing = cur.execute(
                    "SELECT * FROM chamber_versions WHERE idempotency_key = ? "
                    "AND status='ACTIVE';",
                    (envelope.idempotency_key,),
                ).fetchone()
                if existing is not None:
                    cur.execute("COMMIT;")
                    return self._row_to_snapshot(existing, idempotent_replay=True)

                head_row = cur.execute(
                    "SELECT COALESCE(MAX(version_id), 0) AS head FROM chamber_versions "
                    "WHERE status='ACTIVE';"
                ).fetchone()
                head_ver = int(head_row["head"]) if head_row is not None else 0
                if envelope.expected_version != head_ver:
                    raise VersionConflictError(
                        f"Optimistic concurrency conflict: expected version "
                        f"{envelope.expected_version}, active head is {head_ver}"
                    )

                max_row = cur.execute(
                    "SELECT COALESCE(MAX(version_id), 0) AS max_id FROM chamber_versions;"
                ).fetchone()
                next_ver = (int(max_row["max_id"]) if max_row is not None else 0) + 1

                shift_states_json = json.dumps(
                    [list(row) for row in envelope.shift_bay_states],
                    separators=(",", ":"),
                )
                bay_assessments_json = json.dumps(
                    list(envelope.bay_assessments), separators=(",", ":"), sort_keys=True
                )
                cur.execute(
                    """
                    INSERT INTO chamber_versions (
                        version_id, table_version, step_index, idempotency_key,
                        dive_shift_id, active_count, global_scaled_score,
                        global_scaled_weight, global_mean_score, dyadic_digest,
                        ranked_bays_json, weights_json, status, created_ts,
                        shift_bay_states_json, bay_assessments_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?, ?);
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
                        shift_states_json,
                        bay_assessments_json,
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

                # Refresh materialized ledger state: merge this shift's exact integers
                # into the cumulative aggregate and append its toxicity holds.
                prior = cur.execute(
                    "SELECT * FROM ledger_state WHERE state_id = 1;"
                ).fetchone()
                generation = (int(prior["generation"]) if prior is not None else 0) + 1
                prior_aggregate = (
                    self.deserialize_bay_states(prior["aggregate_json"])
                    if prior is not None
                    else {}
                )
                incoming = {
                    st.habitat_bay: st
                    for st in (
                        _row_to_bay_state(list(row)) for row in envelope.shift_bay_states
                    )
                }
                merged_aggregate = _merge_bay_state_map(prior_aggregate, incoming)
                # Materialize the latest per-bay isolation status: newest assessment
                # wins, so the hold set is bounded by bay count, not by shift count.
                prior_status: dict[str, dict[str, object]] = (
                    dict(json.loads(prior["bay_status_json"])) if prior is not None else {}
                )
                for item in envelope.bay_assessments:
                    prior_status[str(item["habitat_bay"])] = dict(item)
                bay_status_json = json.dumps(
                    prior_status, separators=(",", ":"), sort_keys=True
                )
                active_holds = [
                    dict(item)
                    for bay, item in sorted(prior_status.items())
                    if str(item.get("status")) in {"QUARANTINED", "ATTENUATED"}
                ]
                holds_json = self._serialize_holds(active_holds)
                aggregate_json = json.dumps(
                    [
                        _bay_state_to_row(merged_aggregate[bay])
                        for bay in sorted(merged_aggregate)
                    ],
                    separators=(",", ":"),
                )
                cur.execute(
                    """
                    INSERT INTO ledger_state (
                        state_id, generation, head_version, table_version, step_index,
                        weights_json, active_count, global_mean_score, dyadic_digest,
                        ranked_bays_json, aggregate_json, holds_json,
                        bay_status_json, updated_ts
                    ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(state_id) DO UPDATE SET
                        generation=excluded.generation,
                        head_version=excluded.head_version,
                        table_version=excluded.table_version,
                        step_index=excluded.step_index,
                        weights_json=excluded.weights_json,
                        active_count=excluded.active_count,
                        global_mean_score=excluded.global_mean_score,
                        dyadic_digest=excluded.dyadic_digest,
                        ranked_bays_json=excluded.ranked_bays_json,
                        aggregate_json=excluded.aggregate_json,
                        holds_json=excluded.holds_json,
                        bay_status_json=excluded.bay_status_json,
                        updated_ts=excluded.updated_ts;
                    """,
                    (
                        generation,
                        next_ver,
                        envelope.table_version,
                        envelope.step_index,
                        json.dumps(list(envelope.weights), separators=(",", ":")),
                        envelope.active_count,
                        envelope.global_mean_score,
                        envelope.dyadic_digest,
                        json.dumps(list(envelope.ranked_bays), separators=(",", ":")),
                        aggregate_json,
                        holds_json,
                        bay_status_json,
                        now_ts,
                    ),
                )
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise

        snap = self.get_snapshot(next_ver)
        assert snap is not None
        return snap

    # -------------------------------------------------------------- retraction
    def _replay_weights(
        self,
        rows: list[sqlite3.Row],
        fallback_table_version: int = 1,
    ) -> tuple[tuple[float, float, float, float], int, int]:
        """Deterministically replay ranking weight steps over surviving shifts.

        Returns ``(weights, step_index, table_version)``.  Shifts that contributed no
        active candidates never advanced the step index in the live pipeline, so they
        are skipped here as well.  Replaying from a clean initial model yields the
        exact weight trajectory the ledger would have produced had the retracted shift
        never been submitted (including its counterfactual learning-rate cadence).

        With no surviving shifts there is no in-ledger authority for the diving-table
        version; ``fallback_table_version`` (the ledger's last configured version) is
        retained so retracting every shift never regresses the external table fence.
        """
        if not rows:
            return DEFAULT_WEIGHTS, 0, int(fallback_table_version)
        has_any_state = any(
            self.deserialize_bay_states(str(r["shift_bay_states_json"])) for r in rows
        )
        if not has_any_state:
            # Legacy rows without per-shift aggregates: treat the surviving head as
            # authoritative and leave its stored weights untouched.
            head = rows[-1]
            weights_raw = json.loads(head["weights_json"])
            return (
                tuple(float(v) for v in weights_raw),  # type: ignore[return-value]
                int(head["step_index"]),
                int(head["table_version"]),
            )

        accum = DecoRankAccumService(
            AccumPolicy(),
            initial_table_version=int(rows[0]["table_version"]),
        )
        for row in rows:
            row_tv = int(row["table_version"])
            if row_tv > accum.state.table_version:
                accum.advance_table_version(row_tv)
            states = self.deserialize_bay_states(str(row["shift_bay_states_json"]))
            if not states:
                continue
            ranking = self._reducer.finalize_from_bay_states(states)
            if ranking.total_active_count <= 0:
                continue
            accum.accumulate_micro_batch(ranking, table_version=row_tv)
            accum.flush_step(expected_table_version=row_tv)
        return accum.state.weights, accum.state.step_index, accum.state.table_version

    def _cumulative_from_rows(
        self,
        rows: list[sqlite3.Row],
    ) -> tuple[dict[str, BayAggregateState], ReducedChamberRanking]:
        """Exact cumulative bay aggregate and finalized ranking over active shifts."""
        merged: dict[str, BayAggregateState] = {}
        for row in rows:
            incoming = self.deserialize_bay_states(str(row["shift_bay_states_json"]))
            merged = _merge_bay_state_map(merged, incoming)
        return merged, self._reducer.finalize_from_bay_states(merged)

    @staticmethod
    def _rows_carry_aggregates(rows: list[sqlite3.Row]) -> bool:
        """Return True when at least one surviving row carries exact bay aggregates."""
        return any(
            bool(json.loads(str(r["shift_bay_states_json"] or "[]"))) for r in rows
        )

    def _derive_bay_status(
        self,
        rows: list[sqlite3.Row],
    ) -> tuple[dict[str, dict[str, object]], str]:
        """Recompute latest per-bay isolation status from surviving shift rows.

        Each shift row stores all of its bay assessments; the newest surviving
        assessment per bay wins.  The result is bounded by bay count, so handover
        reads stay constant-cost no matter how many shifts were committed.
        """
        status: dict[str, dict[str, object]] = {}
        for row in rows:
            raw = str(row["bay_assessments_json"] or "[]")
            for item in json.loads(raw):
                status[str(item["habitat_bay"])] = dict(item)
        holds = [
            dict(item)
            for bay, item in sorted(status.items())
            if str(item.get("status")) in {"QUARANTINED", "ATTENUATED"}
        ]
        return status, self._serialize_holds(holds)

    def retract_shift(self, dive_shift_id: str) -> RollbackResult:
        """Retract one shift without invalidating any other shift.

        The retracted shift's versions are tombstoned (freeing their idempotency keys
        for a future clean re-submission), its toxicity holds are released, and the
        cumulative summary plus ranking weights are recomputed as if the shift had
        never been submitted.  Later shifts remain ACTIVE.
        """
        with self._conn_lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                head_row = cur.execute(
                    "SELECT COALESCE(MAX(version_id), 0) AS head FROM chamber_versions "
                    "WHERE status='ACTIVE';"
                ).fetchone()
                prev_ver = int(head_row["head"]) if head_row is not None else 0

                active_rows = cur.execute(
                    """
                    SELECT * FROM bell_commits
                    WHERE dive_shift_id = ? AND retracted = 0
                    ORDER BY version_id ASC;
                    """,
                    (dive_shift_id,),
                ).fetchall()
                if not active_rows:
                    raise ValueError(f"Active bell commit not found for shift {dive_shift_id}")

                version_ids = [int(r["version_id"]) for r in active_rows]
                purged_keys: list[str] = []
                for v_id in version_ids:
                    version_row = cur.execute(
                        "SELECT * FROM chamber_versions WHERE version_id = ?;",
                        (v_id,),
                    ).fetchone()
                    if version_row is not None:
                        key = str(version_row["idempotency_key"])
                        if _TOMBSTONE_SEP not in key:
                            purged_keys.append(key)
                            tombstone = f"{key}{_TOMBSTONE_SEP}{v_id}"
                            cur.execute(
                                "UPDATE chamber_versions SET idempotency_key = ?, "
                                "status='RETRACTED' WHERE version_id = ?;",
                                (tombstone, v_id),
                            )
                            cur.execute(
                                "UPDATE bell_commits SET idempotency_key = ? WHERE version_id = ?;",
                                (tombstone, v_id),
                            )
                    cur.execute(
                        "UPDATE bell_commits SET retracted = 1 WHERE version_id = ?;",
                        (v_id,),
                    )
                hold_res = cur.execute(
                    "UPDATE tox_holds SET active = 0 WHERE version_id IN "
                    f"({','.join(str(v) for v in version_ids)}) AND active = 1;"
                )
                released_holds = int(hold_res.rowcount or 0)

                survivors = cur.execute(
                    "SELECT * FROM chamber_versions WHERE status='ACTIVE' "
                    "ORDER BY version_id ASC;"
                ).fetchall()
                survivor_versions = [int(r["version_id"]) for r in survivors]
                merged, ranking = self._cumulative_from_rows(survivors)
                prior_state = cur.execute(
                    "SELECT table_version FROM ledger_state WHERE state_id = 1;"
                ).fetchone()
                fallback_tv = int(prior_state["table_version"]) if prior_state else 1
                weights, step_index, table_version = self._replay_weights(
                    survivors, fallback_table_version=fallback_tv
                )
                restored_version = max(survivor_versions) if survivor_versions else 0
                # Legacy ledgers or envelopes written without per-shift aggregates
                # cannot be recomputed exactly; the surviving head row is then the
                # authoritative summary (a shift retracted without exact integers
                # can only be treated as a rollback to the prior clean head).
                if survivors and not self._rows_carry_aggregates(survivors):
                    head_survivor = survivors[-1]
                    restored_digest = str(head_survivor["dyadic_digest"])
                    restored_active = int(head_survivor["active_count"])
                    restored_mean = float(head_survivor["global_mean_score"])
                    restored_ranked_json = str(head_survivor["ranked_bays_json"])
                else:
                    restored_digest = ranking.dyadic_digest
                    restored_active = ranking.total_active_count
                    restored_mean = ranking.global_mean_score
                    restored_ranked_json = json.dumps(
                        [
                            {
                                "rank": entry.rank,
                                "habitat_bay": entry.habitat_bay,
                                "active_count": entry.active_count,
                                "mean_score": entry.mean_score,
                            }
                            for entry in ranking.ranked_bays
                        ],
                        separators=(",", ":"),
                    )

                generation_row = cur.execute(
                    "SELECT generation FROM ledger_state WHERE state_id = 1;"
                ).fetchone()
                generation = (int(generation_row["generation"]) if generation_row else 0) + 1
                bay_status, holds_json = self._derive_bay_status(survivors)
                bay_status_json = json.dumps(
                    bay_status, separators=(",", ":"), sort_keys=True
                )
                aggregate_json = json.dumps(
                    [_bay_state_to_row(merged[bay]) for bay in sorted(merged)],
                    separators=(",", ":"),
                )
                cur.execute(
                    """
                    INSERT INTO ledger_state (
                        state_id, generation, head_version, table_version, step_index,
                        weights_json, active_count, global_mean_score, dyadic_digest,
                        ranked_bays_json, aggregate_json, holds_json,
                        bay_status_json, updated_ts
                    ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(state_id) DO UPDATE SET
                        generation=excluded.generation,
                        head_version=excluded.head_version,
                        table_version=excluded.table_version,
                        step_index=excluded.step_index,
                        weights_json=excluded.weights_json,
                        active_count=excluded.active_count,
                        global_mean_score=excluded.global_mean_score,
                        dyadic_digest=excluded.dyadic_digest,
                        ranked_bays_json=excluded.ranked_bays_json,
                        aggregate_json=excluded.aggregate_json,
                        holds_json=excluded.holds_json,
                        bay_status_json=excluded.bay_status_json,
                        updated_ts=excluded.updated_ts;
                    """,
                    (
                        generation,
                        restored_version,
                        table_version,
                        step_index,
                        json.dumps(list(weights), separators=(",", ":")),
                        restored_active,
                        restored_mean,
                        restored_digest,
                        restored_ranked_json,
                        aggregate_json,
                        holds_json,
                        bay_status_json,
                        int(time.time()),
                    ),
                )
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise

        return RollbackResult(
            previous_version=prev_ver,
            restored_version=restored_version,
            restored_table_version=table_version,
            restored_step_index=step_index,
            restored_weights=weights,
            restored_digest=restored_digest,
            purged_commits=tuple(purged_keys),
            released_holds=released_holds,
        )

    def rollback_to_version(self, target_version: int) -> RollbackResult:
        """Roll back all active versions newer than target_version atomically."""
        with self._conn_lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                head_row = cur.execute(
                    "SELECT COALESCE(MAX(version_id), 0) AS head FROM chamber_versions "
                    "WHERE status='ACTIVE';"
                ).fetchone()
                prev_ver = int(head_row["head"]) if head_row is not None else 0
                if target_version < 0 or target_version > prev_ver:
                    raise ValueError(
                        f"Invalid target_version={target_version}; active head is {prev_ver}"
                    )

                purged_rows = cur.execute(
                    """
                    SELECT version_id, idempotency_key FROM chamber_versions
                    WHERE version_id > ? AND status = 'ACTIVE'
                    ORDER BY version_id ASC;
                    """,
                    (target_version,),
                ).fetchall()
                purged_keys = tuple(str(r["idempotency_key"]) for r in purged_rows)

                for r in purged_rows:
                    v_id = int(r["version_id"])
                    key = str(r["idempotency_key"])
                    if _TOMBSTONE_SEP not in key:
                        tombstone = f"{key}{_TOMBSTONE_SEP}{v_id}"
                        cur.execute(
                            "UPDATE chamber_versions SET idempotency_key = ?, "
                            "status='ROLLED_BACK' WHERE version_id = ?;",
                            (tombstone, v_id),
                        )
                        cur.execute(
                            "UPDATE bell_commits SET idempotency_key = ? WHERE version_id = ?;",
                            (tombstone, v_id),
                        )
                    else:
                        cur.execute(
                            "UPDATE chamber_versions SET status='ROLLED_BACK' "
                            "WHERE version_id = ?;",
                            (v_id,),
                        )
                    cur.execute(
                        "UPDATE bell_commits SET retracted = 1 WHERE version_id = ?;",
                        (v_id,),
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
            weights = DEFAULT_WEIGHTS
            result = RollbackResult(
                previous_version=prev_ver,
                restored_version=0,
                restored_table_version=1,
                restored_step_index=0,
                restored_weights=weights,
                restored_digest="",
                purged_commits=purged_keys,
                released_holds=released_holds,
            )
        else:
            restored = self._row_to_snapshot(target_row)
            weights = restored.weights
            result = RollbackResult(
                previous_version=prev_ver,
                restored_version=restored.version_id,
                restored_table_version=restored.table_version,
                restored_step_index=restored.step_index,
                restored_weights=restored.weights,
                restored_digest=restored.dyadic_digest,
                purged_commits=purged_keys,
                released_holds=released_holds,
            )
        # Refresh materialized state from the surviving ACTIVE rows.
        self._refresh_ledger_state_from_active(
            restored_weights=weights,
            restored_table_version=result.restored_table_version,
            restored_step_index=result.restored_step_index,
            restored_digest=result.restored_digest,
        )
        return result

    def _refresh_ledger_state_from_active(
        self,
        restored_weights: tuple[float, float, float, float],
        restored_table_version: int,
        restored_step_index: int,
        restored_digest: str,
    ) -> None:
        """Rebuild materialized ledger state after a rollback using ACTIVE rows."""
        with self._conn_lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                survivors = cur.execute(
                    "SELECT * FROM chamber_versions WHERE status='ACTIVE' "
                    "ORDER BY version_id ASC;"
                ).fetchall()
                merged: dict[str, BayAggregateState] = {}
                for row in survivors:
                    merged = _merge_bay_state_map(
                        merged,
                        self.deserialize_bay_states(str(row["shift_bay_states_json"])),
                    )
                if survivors:
                    ranking = self._reducer.finalize_from_bay_states(merged)
                    active_count = ranking.total_active_count
                    mean = ranking.global_mean_score
                    digest = restored_digest if not merged else ranking.dyadic_digest
                    ranked_json = json.dumps(
                        [
                            {
                                "rank": e.rank,
                                "habitat_bay": e.habitat_bay,
                                "active_count": e.active_count,
                                "mean_score": e.mean_score,
                            }
                            for e in ranking.ranked_bays
                        ],
                        separators=(",", ":"),
                    )
                    head_version = max(int(r["version_id"]) for r in survivors)
                else:
                    active_count = 0
                    mean = 0.0
                    digest = ""
                    ranked_json = "[]"
                    head_version = 0
                bay_status, holds_json = self._derive_bay_status(survivors)
                bay_status_json = json.dumps(
                    bay_status, separators=(",", ":"), sort_keys=True
                )
                aggregate_json = json.dumps(
                    [_bay_state_to_row(merged[bay]) for bay in sorted(merged)],
                    separators=(",", ":"),
                )
                generation_row = cur.execute(
                    "SELECT generation FROM ledger_state WHERE state_id = 1;"
                ).fetchone()
                generation = (int(generation_row["generation"]) if generation_row else 0) + 1
                cur.execute(
                    """
                    INSERT INTO ledger_state (
                        state_id, generation, head_version, table_version, step_index,
                        weights_json, active_count, global_mean_score, dyadic_digest,
                        ranked_bays_json, aggregate_json, holds_json,
                        bay_status_json, updated_ts
                    ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(state_id) DO UPDATE SET
                        generation=excluded.generation,
                        head_version=excluded.head_version,
                        table_version=excluded.table_version,
                        step_index=excluded.step_index,
                        weights_json=excluded.weights_json,
                        active_count=excluded.active_count,
                        global_mean_score=excluded.global_mean_score,
                        dyadic_digest=excluded.dyadic_digest,
                        ranked_bays_json=excluded.ranked_bays_json,
                        aggregate_json=excluded.aggregate_json,
                        holds_json=excluded.holds_json,
                        bay_status_json=excluded.bay_status_json,
                        updated_ts=excluded.updated_ts;
                    """,
                    (
                        generation,
                        head_version,
                        restored_table_version,
                        restored_step_index,
                        json.dumps(list(restored_weights), separators=(",", ":")),
                        active_count,
                        mean,
                        digest,
                        ranked_json,
                        aggregate_json,
                        holds_json,
                        bay_status_json,
                        int(time.time()),
                    ),
                )
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise

    # ---------------------------------------------------------------- handover
    def handover(
        self,
        deadline_ms: float = 50.0,
        expected_generation: int | None = None,
    ) -> HandoverSnapshot:
        """Return one coherent, authoritative ledger view within a hard deadline.

        The snapshot is read from the single materialized ``ledger_state`` row, so it
        never contains a retracted shift and its cost is independent of ledger size.
        If a concurrent retraction changed the ledger away from the caller's
        ``expected_generation``, the system adjudicates by returning the fresh
        authoritative generation with ``adjudicated=True``; callers must never use a
        stale (pre-retraction) view.  If the deadline expires, the result is flagged
        unusable.
        """
        start = time.monotonic()
        deadline_s = max(float(deadline_ms), 0.0) / 1000.0

        def _elapsed_ms() -> float:
            return (time.monotonic() - start) * 1000.0

        def _unusable(status: str) -> HandoverSnapshot:
            return HandoverSnapshot(
                usable=False,
                status=status,
                generation=-1,
                head_version=-1,
                table_version=-1,
                step_index=-1,
                weights=DEFAULT_WEIGHTS,
                active_count=0,
                global_mean_score=0.0,
                dyadic_digest="",
                timed_out=True,
                expected_generation=expected_generation,
                elapsed_ms=_elapsed_ms(),
            )

        try:
            row = self._read_ledger_row_in_snapshot(deadline_s)
        except sqlite3.OperationalError:
            return _unusable("deadline_exceeded")
        except sqlite3.Error:
            return _unusable("ledger_error")

        if _elapsed_ms() > float(deadline_ms) and deadline_ms > 0:
            return _unusable("deadline_exceeded")

        if row is None:
            generation = 0
            head_version = 0
            table_version = 1
            step_index = 0
            weights = DEFAULT_WEIGHTS
            active_count = 0
            mean = 0.0
            digest = ""
            ranked: list[dict[str, object]] = []
            holds: list[dict[str, object]] = []
        else:
            generation = int(row["generation"])
            head_version = int(row["head_version"])
            table_version = int(row["table_version"])
            step_index = int(row["step_index"])
            weights = tuple(float(v) for v in json.loads(row["weights_json"]))  # type: ignore[assignment]
            active_count = int(row["active_count"])
            mean = float(row["global_mean_score"])
            digest = str(row["dyadic_digest"])
            ranked = list(json.loads(row["ranked_bays_json"]))
            holds = list(json.loads(row["holds_json"]))

        adjudicated = (
            expected_generation is not None and expected_generation != generation
        )
        return HandoverSnapshot(
            usable=True,
            status="adjudicated" if adjudicated else "ok",
            generation=generation,
            head_version=head_version,
            table_version=table_version,
            step_index=step_index,
            weights=weights,
            active_count=active_count,
            global_mean_score=mean,
            dyadic_digest=digest,
            ranked_bays=tuple(ranked),
            active_tox_holds=tuple(holds),
            held_bay_count=len(holds),
            adjudicated=adjudicated,
            timed_out=False,
            expected_generation=expected_generation,
            elapsed_ms=_elapsed_ms(),
        )

    def _read_ledger_row_in_snapshot(self, deadline_s: float) -> sqlite3.Row | None:
        """Read the ledger state atomically under a hard, deadline-bounded wait."""
        if self._db_path in {":memory:", ""}:
            # Shared in-memory ledger: wait for the primary connection's lock but never
            # longer than the deadline, so a concurrent retraction cannot stall the
            # handover query past its time limit.
            acquired = self._conn_lock.acquire(timeout=max(deadline_s, 0.0))
            if not acquired:
                raise sqlite3.OperationalError("deadline exceeded waiting for ledger lock")
            try:
                return self._conn.execute(
                    "SELECT * FROM ledger_state WHERE state_id = 1;"
                ).fetchone()
            finally:
                self._conn_lock.release()

        timeout_s = max(deadline_s, 0.001)
        timeout_ms = max(int(deadline_s * 1000.0), 1)
        conn = sqlite3.connect(
            self._db_path,
            timeout=timeout_s,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout={timeout_ms};")
            # BEGIN IMMEDIATE serializes this read against committing writers.  A
            # plain read transaction would be answered from the pre-retraction WAL
            # snapshot and could still contain a shift whose retraction is committing
            # -- exactly the "result that misleads scheduling".  With IMMEDIATE the
            # query either waits for the retraction to commit (seeing the clean,
            # post-retraction generation) or exhausts busy_timeout and is reported
            # unusable, never returning a snapshot that mixes in a retracted shift.
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT * FROM ledger_state WHERE state_id = 1;"
            ).fetchone()
            conn.execute("COMMIT;")
            return row
        finally:
            conn.close()
