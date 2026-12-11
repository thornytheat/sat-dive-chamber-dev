"""Data contracts for shifted heliox depth moment standardization."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class NormalizationPolicy:
    """Numerical thresholds for feature standardization and CNS weighting."""

    variance_floor: float = 1e-12
    cns_temperature: float = 25.0
    max_z_clip: float = 8.0
    depth_weight: float = 0.30
    ppo2_weight: float = 0.25
    run_hours_weight: float = 0.20
    deco_hours_weight: float = 0.25


@dataclass(frozen=True)
class MomentBucket:
    """Mergeable exact shifted centered moment accumulator for one scalar stream."""

    count: int
    anchor: Decimal
    sum_delta: Decimal
    sum_sq_delta: Decimal

    def mean_decimal(self) -> Decimal:
        """Compute exact shifted mean."""
        if self.count <= 0:
            return Decimal("0")
        return self.anchor + (self.sum_delta / Decimal(self.count))

    def variance_decimal(self) -> Decimal:
        """Compute population variance from shifted centered deviations."""
        if self.count <= 1:
            return Decimal("0")
        n = Decimal(self.count)
        mean_d = self.sum_delta / n
        raw_var = (self.sum_sq_delta / n) - (mean_d * mean_d)
        return raw_var if raw_var > Decimal("0") else Decimal("0")


@dataclass(frozen=True)
class DepthFeatureStats:
    """Standardization summary statistics for one habitat bay or global slice."""

    habitat_bay: str
    count: int
    mean_depth: float
    std_depth: float
    mean_ppo2: float
    std_ppo2: float
    mean_run_hours: float
    std_run_hours: float
    mean_deco_hours: float
    std_deco_hours: float
    zero_variance_fields: tuple[str, ...]
    depth_bucket: MomentBucket
    ppo2_bucket: MomentBucket
    run_bucket: MomentBucket
    deco_bucket: MomentBucket


@dataclass(frozen=True)
class NormalizedCrewFeature:
    """Standardized physiological and operational features for one bell-run crew."""

    record_id: str
    habitat_bay: str
    bell_id: str
    crew_id: str
    z_depth: float
    z_ppo2: float
    z_run_hours: float
    z_deco_hours: float
    cns_confidence_weight: float
    composite_suitability: float
    raw_slot_score: float
