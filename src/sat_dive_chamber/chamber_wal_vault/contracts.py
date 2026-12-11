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
