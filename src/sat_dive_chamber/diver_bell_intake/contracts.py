"""Data contracts for saturation diving bell-run intake and slicing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BellRunRecord:
    """Single crew-to-chamber telemetry record from a saturation bell run."""

    dive_shift_id: str
    bell_id: str
    habitat_bay: str
    crew_id: str
    event_ts: int
    storage_depth_bar: float
    ppo2_bar: float
    bell_run_hours: float
    cum_deco_hours: float
    cns_load_pct: float
    co2_scrub_ppm: float
    chamber_slot_score: float
    is_maintenance_lock: bool = False
    is_padding: bool = False
    table_version: int = 1

    def canonical_key(self) -> tuple[str, str, str, str, int]:
        """Return deterministic ordering key independent of arrival order."""
        return (
            self.habitat_bay,
            self.bell_id,
            self.crew_id,
            self.dive_shift_id,
            self.event_ts,
        )

    def record_id(self) -> str:
        """Return stable string identifier for deduplication and retraction."""
        return (
            f"{self.habitat_bay}|{self.bell_id}|{self.crew_id}|"
            f"{self.dive_shift_id}|{self.event_ts}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into a JSON-compatible dictionary for WAL replay."""
        return {
            "dive_shift_id": self.dive_shift_id,
            "bell_id": self.bell_id,
            "habitat_bay": self.habitat_bay,
            "crew_id": self.crew_id,
            "event_ts": self.event_ts,
            "storage_depth_bar": self.storage_depth_bar,
            "ppo2_bar": self.ppo2_bar,
            "bell_run_hours": self.bell_run_hours,
            "cum_deco_hours": self.cum_deco_hours,
            "cns_load_pct": self.cns_load_pct,
            "co2_scrub_ppm": self.co2_scrub_ppm,
            "chamber_slot_score": self.chamber_slot_score,
            "is_maintenance_lock": self.is_maintenance_lock,
            "is_padding": self.is_padding,
            "table_version": self.table_version,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BellRunRecord":
        """Construct a validated record from a JSON-compatible dictionary."""
        return cls(
            dive_shift_id=str(payload["dive_shift_id"]),
            bell_id=str(payload["bell_id"]),
            habitat_bay=str(payload["habitat_bay"]),
            crew_id=str(payload["crew_id"]),
            event_ts=int(payload["event_ts"]),
            storage_depth_bar=float(payload["storage_depth_bar"]),
            ppo2_bar=float(payload["ppo2_bar"]),
            bell_run_hours=float(payload["bell_run_hours"]),
            cum_deco_hours=float(payload["cum_deco_hours"]),
            cns_load_pct=float(payload["cns_load_pct"]),
            co2_scrub_ppm=float(payload["co2_scrub_ppm"]),
            chamber_slot_score=float(payload["chamber_slot_score"]),
            is_maintenance_lock=bool(payload.get("is_maintenance_lock", False)),
            is_padding=bool(payload.get("is_padding", False)),
            table_version=int(payload.get("table_version", 1)),
        )


@dataclass(frozen=True)
class IntakeWindowPolicy:
    """Causal window and filtering thresholds for bell-run candidate intake."""

    cutoff_ts: int
    expected_table_version: int | None = None
    allowed_bays: tuple[str, ...] = ()
    min_storage_depth_bar: float = 0.0
    sentinel_crew_ids: tuple[str, ...] = ("", "PAD", "LOCK", "MAINT", "NULL")


@dataclass(frozen=True)
class IntakeExclusionCounts:
    """Breakdown of excluded records during intake screening."""

    future_ts: int = 0
    maintenance_lock: int = 0
    padding_slot: int = 0
    sentinel_id: int = 0
    non_finite: int = 0
    disallowed_bay: int = 0
    invalid_depth: int = 0
    stale_version: int = 0
    duplicate_key: int = 0

    def total_excluded(self) -> int:
        """Return total count of dropped candidate records."""
        return (
            self.future_ts
            + self.maintenance_lock
            + self.padding_slot
            + self.sentinel_id
            + self.non_finite
            + self.disallowed_bay
            + self.invalid_depth
            + self.stale_version
            + self.duplicate_key
        )


@dataclass(frozen=True)
class BaySliceBatch:
    """Canonically ordered active records partitioned by decompression bay."""

    cutoff_ts: int
    active_records: tuple[BellRunRecord, ...]
    by_bay: dict[str, tuple[BellRunRecord, ...]] = field(default_factory=dict)
    exclusions: IntakeExclusionCounts = field(default_factory=IntakeExclusionCounts)
