"""Data contracts for SQLite WAL chamber assignment checkpoint ledger."""

from __future__ import annotations

from dataclasses import dataclass, field


class VersionConflictError(RuntimeError):
    """Raised when a commit's expected_version does not match current WAL head."""


@dataclass(frozen=True)
class CommitEnvelope:
    """Optimistic-concurrency write payload for committing a bell-run shift."""

    idempotency_key: str
    dive_shift_id: str
    expected_version: int
    table_version: int
    step_index: int
    active_count: int
    global_scaled_score: int
    global_scaled_weight: int
    global_mean_score: float
    dyadic_digest: str
    ranked_bays: tuple[dict[str, object], ...] = ()
    weights: tuple[float, float, float, float] = (0.30, 0.25, 0.20, 0.25)
    tox_holds: tuple[dict[str, object], ...] = ()
    # Every bay assessment (including OK) for this shift, used to materialize the
    # latest per-bay isolation state without growing with the number of shifts.
    bay_assessments: tuple[dict[str, object], ...] = ()
    # Exact 10^12 integer bay aggregates contributed by this shift only.  They let
    # the ledger rebuild a cumulative chamber summary and retract a single shift
    # without disturbing any other shift.
    shift_bay_states: tuple[tuple[object, ...], ...] = ()


@dataclass(frozen=True)
class VersionSnapshot:
    """Persisted chamber assignment version row returned from the WAL vault."""

    version_id: int
    table_version: int
    step_index: int
    idempotency_key: str
    dive_shift_id: str
    active_count: int
    global_scaled_score: int
    global_scaled_weight: int
    global_mean_score: float
    dyadic_digest: str
    ranked_bays: tuple[dict[str, object], ...] = ()
    weights: tuple[float, float, float, float] = (0.30, 0.25, 0.20, 0.25)
    status: str = "ACTIVE"
    idempotent_replay: bool = False


@dataclass(frozen=True)
class ToxHoldRecord:
    """Quarantined or attenuated habitat bay audit record."""

    hold_id: int
    version_id: int
    habitat_bay: str
    status: str
    risk_score: float
    reason: str
    active: bool


@dataclass(frozen=True)
class RollbackResult:
    """Result of rolling back or retracting a shift in the WAL vault."""

    previous_version: int
    restored_version: int
    restored_table_version: int
    restored_step_index: int
    restored_weights: tuple[float, float, float, float]
    restored_digest: str
    purged_commits: tuple[str, ...] = field(default_factory=tuple)
    released_holds: int = 0


@dataclass(frozen=True)
class LedgerStateSnapshot:
    """Materialized active ledger state used for restart recovery and handover queries."""

    generation: int
    head_version: int
    table_version: int
    step_index: int
    weights: tuple[float, float, float, float]
    active_count: int
    global_mean_score: float
    dyadic_digest: str
    ranked_bays: tuple[dict[str, object], ...] = ()
    aggregate_json: str = "{}"
    holds_json: str = "[]"
    bay_status_json: str = "{}"


@dataclass(frozen=True)
class HandoverSnapshot:
    """Coherent, adjudicated view of ledger state for the next crew shift handover."""

    usable: bool
    status: str
    generation: int
    head_version: int
    table_version: int
    step_index: int
    weights: tuple[float, float, float, float]
    active_count: int
    global_mean_score: float
    dyadic_digest: str
    ranked_bays: tuple[dict[str, object], ...] = ()
    active_tox_holds: tuple[dict[str, object], ...] = ()
    held_bay_count: int = 0
    adjudicated: bool = False
    timed_out: bool = False
    expected_generation: int | None = None
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Serialize the handover snapshot into a JSON-compatible dictionary."""
        return {
            "usable": self.usable,
            "status": self.status,
            "generation": self.generation,
            "head_version": self.head_version,
            "table_version": self.table_version,
            "step_index": self.step_index,
            "weights": list(self.weights),
            "ranked_bays": list(self.ranked_bays),
            "active_count": self.active_count,
            "global_mean_score": self.global_mean_score,
            "dyadic_digest": self.dyadic_digest,
            "active_tox_holds": list(self.active_tox_holds),
            "held_bay_count": self.held_bay_count,
            "adjudicated": self.adjudicated,
            "timed_out": self.timed_out,
            "expected_generation": self.expected_generation,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }
