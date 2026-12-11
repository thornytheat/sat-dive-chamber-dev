"""Batch-parity equivalence verifier and tracemalloc O(N) memory baseline."""

from sat_dive_chamber.dive_equiv_bench.contracts import (
    EquivBenchReport,
    MemoryProbeResult,
    ParityScenarioResult,
)
from sat_dive_chamber.dive_equiv_bench.service import DiveEquivBenchService

__all__ = [
    "DiveEquivBenchService",
    "EquivBenchReport",
    "MemoryProbeResult",
    "ParityScenarioResult",
]
