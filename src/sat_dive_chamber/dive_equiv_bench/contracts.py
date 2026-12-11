"""Data contracts for multi-mode ranking parity and linear memory probing."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParityScenarioResult:
    """Parity verification outcome for one execution partitioning mode."""

    mode: str
    active_count: int
    global_mean_score: float
    global_scaled_score: int
    max_abs_diff: float
    dyadic_digest: str
    ranked_bay_order: tuple[str, ...]
    weights: tuple[float, float, float, float]
    passed: bool


@dataclass(frozen=True)
class MemoryProbeResult:
    """Linear O(N) memory growth check captured via stdlib tracemalloc."""

    n_small: int
    n_large: int
    peak_kb_small: float
    peak_kb_large: float
    growth_ratio: float
    expected_scale_factor: float
    linear_ok: bool


@dataclass(frozen=True)
class EquivBenchReport:
    """Combined parity suite, latency p95, throughput, and memory report."""

    baseline_digest: str
    scenarios: tuple[ParityScenarioResult, ...]
    all_parity_passed: bool
    max_diff_across_modes: float
    throughput_items_per_sec: float
    p95_ms: float
    peak_memory_kb: float
    memory_probe: MemoryProbeResult

    def to_dict(self) -> dict[str, object]:
        """Serialize report into a JSON-ready dictionary."""
        return {
            "baseline_digest": self.baseline_digest,
            "all_parity_passed": self.all_parity_passed,
            "max_diff_across_modes": self.max_diff_across_modes,
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_ms": round(self.p95_ms, 4),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "scenarios": [
                {
                    "mode": s.mode,
                    "active_count": s.active_count,
                    "global_mean_score": s.global_mean_score,
                    "max_abs_diff": s.max_abs_diff,
                    "dyadic_digest": s.dyadic_digest,
                    "ranked_bay_order": list(s.ranked_bay_order),
                    "weights": list(s.weights),
                    "passed": s.passed,
                }
                for s in self.scenarios
            ],
            "memory_probe": {
                "n_small": self.memory_probe.n_small,
                "n_large": self.memory_probe.n_large,
                "peak_kb_small": round(self.memory_probe.peak_kb_small, 2),
                "peak_kb_large": round(self.memory_probe.peak_kb_large, 2),
                "growth_ratio": round(self.memory_probe.growth_ratio, 3),
                "expected_scale_factor": round(self.memory_probe.expected_scale_factor, 2),
                "linear_ok": self.memory_probe.linear_ok,
            },
        }
