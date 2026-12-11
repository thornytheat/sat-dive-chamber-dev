"""Data contracts for fixed-scale integer dyadic-tree bay reduction."""

from __future__ import annotations

from dataclasses import dataclass, field

FIXED_SCALE: int = 10**12


@dataclass(frozen=True)
class ScoredCandidate:
    """Quantization-ready chamber assignment candidate produced from crew features."""

    record_id: str
    habitat_bay: str
    bell_id: str
    crew_id: str
    suitability_score: float
    tox_weight: float
    raw_slot_score: float
    feature_vector: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class BayAggregateState:
    """Exact 10^12 fixed-scale integer aggregate state for one habitat bay."""

    habitat_bay: str
    active_count: int
    scaled_weighted_score: int
    scaled_weight_sum: int
    scaled_raw_score_sum: int
    scaled_grad_sums: tuple[int, int, int, int] = (0, 0, 0, 0)

    def mean_score(self) -> float:
        """Compute guarded weighted mean assignment score for the bay."""
        if self.active_count <= 0 or self.scaled_weight_sum <= 0:
            return 0.0
        return float(self.scaled_weighted_score) / float(self.scaled_weight_sum)


@dataclass(frozen=True)
class RankedBayEntry:
    """Deterministic ranked chamber bay recommendation output."""

    rank: int
    habitat_bay: str
    active_count: int
    mean_score: float
    scaled_weighted_score: int
    scaled_weight_sum: int


@dataclass(frozen=True)
class ReducedChamberRanking:
    """Global chamber bay ranking and exact fixed-scale reduction digest."""

    bay_states: dict[str, BayAggregateState] = field(default_factory=dict)
    ranked_bays: tuple[RankedBayEntry, ...] = ()
    total_active_count: int = 0
    global_scaled_weighted_score: int = 0
    global_scaled_weight_sum: int = 0
    global_mean_score: float = 0.0
    dyadic_digest: str = ""
