"""Data contracts for hyperoxic and CO2-scrubber bay risk gating."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ToxGuardPolicy:
    """Physiological safety ceilings and diving-table version gate."""

    active_table_version: int = 1
    max_ppo2_bar: float = 0.60
    quarantine_ppo2_bar: float = 0.85
    max_co2_ppm: float = 900.0
    quarantine_co2_ppm: float = 1500.0
    max_cns_pct: float = 70.0
    quarantine_cns_pct: float = 95.0
    attenuation_floor: float = 0.15


@dataclass(frozen=True)
class BayRiskAssessment:
    """Evaluated hyperoxic/CO2 risk status for a single decompression bay."""

    habitat_bay: str
    record_count: int
    max_ppo2_bar: float
    max_co2_ppm: float
    max_cns_pct: float
    normalized_risk: float
    attenuation_factor: float
    status: str
    reason: str


@dataclass(frozen=True)
class ToxScreenReport:
    """Aggregated screening result across all bays in a bell-run batch."""

    active_table_version: int
    assessments: dict[str, BayRiskAssessment] = field(default_factory=dict)
    quarantined_bays: tuple[str, ...] = ()
    attenuated_bays: tuple[str, ...] = ()
    stale_rejected_ids: tuple[str, ...] = ()
    record_weights: dict[str, float] = field(default_factory=dict)

    def bay_weight(self, habitat_bay: str) -> float:
        """Return effective attenuation multiplier for a habitat bay."""
        assessment = self.assessments.get(habitat_bay)
        if assessment is None:
            return 0.0
        return assessment.attenuation_factor
