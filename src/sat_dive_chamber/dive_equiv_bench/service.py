"""Single/micro/full/shuffled/multi-bay/padded parity verifier and memory probe."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from sat_dive_chamber.deco_rank_accum.service import DecoRankAccumService
from sat_dive_chamber.dive_equiv_bench.contracts import (
    EquivBenchReport,
    MemoryProbeResult,
    ParityScenarioResult,
)
from sat_dive_chamber.diver_bell_intake.contracts import (
    BellRunRecord,
    IntakeWindowPolicy,
)
from sat_dive_chamber.diver_bell_intake.service import BellIntakeService
from sat_dive_chamber.habitat_bay_reduce.contracts import ReducedChamberRanking
from sat_dive_chamber.habitat_bay_reduce.service import HabitatBayReduceService
from sat_dive_chamber.heliox_depth_norm.service import HelioxDepthNormService
from sat_dive_chamber.oxygen_tox_guard.contracts import ToxGuardPolicy
from sat_dive_chamber.oxygen_tox_guard.service import OxygenToxGuardService


class DiveEquivBenchService:
    """Verify strict numerical invariance across batch shapes and O(N) memory scaling."""

    def __init__(self) -> None:
        self._intake = BellIntakeService()
        self._norm = HelioxDepthNormService()
        self._reducer = HabitatBayReduceService()

    def generate_synthetic_workload(
        self,
        num_items: int = 36,
        cutoff_ts: int = 1733745600,
        table_version: int = 3,
        seed: int = 2026,
    ) -> tuple[BellRunRecord, ...]:
        """Generate deterministic multi-bay saturation diving telemetry records."""
        rng = random.Random(seed)
        bays = ("BAY-STBD-A", "BAY-STBD-B", "BAY-PORT-A", "BAY-PORT-B")
        records: list[BellRunRecord] = []
        for idx in range(num_items):
            bay = bays[idx % len(bays)]
            bell_num = (idx % 3) + 1
            # Keep BAY-PORT-B occasionally elevated to exercise attenuation path.
            ppo2 = 0.42 + rng.uniform(0.0, 0.14)
            co2 = 310.0 + rng.uniform(0.0, 260.0)
            cns = 20.0 + rng.uniform(0.0, 35.0)
            if bay == "BAY-PORT-B" and idx % 8 == 3:
                ppo2 = 0.66
                co2 = 1020.0
                cns = 74.0
            records.append(
                BellRunRecord(
                    dive_shift_id=f"SYN-SHIFT-{idx // 12:02d}",
                    bell_id=f"BELL-{bay[-6:]}-{bell_num:02d}",
                    habitat_bay=bay,
                    crew_id=f"DIV-{idx + 1:04d}",
                    event_ts=cutoff_ts - 3600 + (idx * 15),
                    storage_depth_bar=16.0 + rng.uniform(0.5, 12.0),
                    ppo2_bar=round(ppo2, 4),
                    bell_run_hours=round(3.5 + rng.uniform(0.2, 3.8), 3),
                    cum_deco_hours=round(10.0 + rng.uniform(1.0, 22.0), 3),
                    cns_load_pct=round(cns, 3),
                    co2_scrub_ppm=round(co2, 2),
                    chamber_slot_score=round(0.55 + rng.uniform(0.0, 0.42), 4),
                    is_maintenance_lock=False,
                    is_padding=False,
                    table_version=table_version,
                )
            )
        return tuple(records)

    def _run_partitioned_pipeline(
        self,
        records: Sequence[BellRunRecord],
        cutoff_ts: int,
        table_version: int,
        chunks: Sequence[Sequence[BellRunRecord]],
    ) -> tuple[ReducedChamberRanking, tuple[float, float, float, float]]:
        """Execute two-stage associative stats + tox merge + dyadic reduction over chunks."""
        policy = IntakeWindowPolicy(cutoff_ts=cutoff_ts, expected_table_version=table_version)
        guard = OxygenToxGuardService(ToxGuardPolicy(active_table_version=table_version))

        # Stage 1: per-chunk intake screening, associative moment stats, and tox reports.
        active_chunks: list[tuple[BellRunRecord, ...]] = []
        merged_stats = None
        merged_tox = None

        for chunk in chunks:
            sliced = self._intake.screen_and_slice(chunk, policy)
            if not sliced.active_records:
                continue
            active_chunks.append(sliced.active_records)
            chunk_stats = self._norm.compute_stats(sliced.active_records, habitat_bay="ALL")
            chunk_tox = guard.screen_records(sliced.active_records, active_table_version=table_version)
            merged_stats = (
                chunk_stats
                if merged_stats is None
                else self._norm.merge_stats(merged_stats, chunk_stats, habitat_bay="ALL")
            )
            merged_tox = (
                chunk_tox
                if merged_tox is None
                else guard.merge_reports(merged_tox, chunk_tox)
            )

        if merged_stats is None or merged_tox is None:
            empty_rank = self._reducer.reduce_candidates(())
            accum = DecoRankAccumService(initial_table_version=table_version)
            return empty_rank, accum.state.weights

        # Stage 2: transform each chunk using the exact merged stats & tox report, reduce & merge.
        accum = DecoRankAccumService(initial_table_version=table_version)
        merged_ranking: ReducedChamberRanking | None = None
        for active_chunk in active_chunks:
            feats = self._norm.transform_records(active_chunk, merged_stats)
            cands = self._reducer.build_candidates(feats, merged_tox)
            sub_rank = self._reducer.reduce_candidates(cands)
            accum.accumulate_micro_batch(sub_rank, table_version=table_version)
            merged_ranking = (
                sub_rank
                if merged_ranking is None
                else self._reducer.merge_rankings(merged_ranking, sub_rank)
            )

        assert merged_ranking is not None
        step_res = accum.flush_step(expected_table_version=table_version)
        return merged_ranking, step_res.weights

    def probe_linear_memory(
        self,
        n_small: int = 60,
        n_large: int = 240,
        cutoff_ts: int = 1733745600,
        table_version: int = 3,
    ) -> MemoryProbeResult:
        """Verify peak allocation scales linearly with record count via tracemalloc."""
        small_recs = self.generate_synthetic_workload(n_small, cutoff_ts, table_version, seed=101)
        large_recs = self.generate_synthetic_workload(n_large, cutoff_ts, table_version, seed=202)

        def _measure_kb(recs: Sequence[BellRunRecord]) -> float:
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            tracemalloc.reset_peak()
            self._run_partitioned_pipeline(recs, cutoff_ts, table_version, (recs,))
            _, peak_bytes = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            return peak_bytes / 1024.0

        peak_small = max(_measure_kb(small_recs), 0.1)
        peak_large = max(_measure_kb(large_recs), 0.1)
        scale_factor = float(n_large) / float(max(n_small, 1))
        growth_ratio = peak_large / peak_small
        # Linear O(N) plus fixed Python overhead stays well under 2.5x the N scale factor.
        linear_ok = growth_ratio <= (scale_factor * 2.5)
        return MemoryProbeResult(
            n_small=n_small,
            n_large=n_large,
            peak_kb_small=peak_small,
            peak_kb_large=peak_large,
            growth_ratio=growth_ratio,
            expected_scale_factor=scale_factor,
            linear_ok=linear_ok,
        )

    def run_parity_suite(
        self,
        records: Sequence[BellRunRecord] | None = None,
        cutoff_ts: int = 1733745600,
        table_version: int = 3,
        micro_batch_size: int = 3,
        bench_batches: int = 4,
    ) -> EquivBenchReport:
        """Compare single, micro, full, shuffled, multi-bay, and padded execution modes."""
        base_records = (
            tuple(records)
            if records is not None
            else self.generate_synthetic_workload(36, cutoff_ts, table_version)
        )
        rng = random.Random(9825)
        shuffled = list(base_records)
        rng.shuffle(shuffled)

        padded = self._intake.inject_padding_and_locks(
            base_records,
            cutoff_ts=cutoff_ts,
            pad_count=4,
            lock_count=3,
            future_count=3,
        )
        bay_groups = list(self._intake.partition_by_bay(base_records).values())

        mode_chunks: list[tuple[str, Sequence[Sequence[BellRunRecord]]]] = [
            ("full", (base_records,)),
            ("single", tuple((rec,) for rec in base_records)),
            ("micro", self._intake.slice_micro_batches(base_records, micro_batch_size)),
            ("shuffled", (tuple(shuffled),)),
            ("multi_bay", tuple(bay_groups)),
            ("padded", (padded,)),
        ]

        latencies_ms: list[float] = []
        raw_results: list[tuple[str, ReducedChamberRanking, tuple[float, float, float, float]]] = []
        for mode, chunks in mode_chunks:
            t0 = time.perf_counter()
            ranking, weights = self._run_partitioned_pipeline(
                base_records,
                cutoff_ts=cutoff_ts,
                table_version=table_version,
                chunks=chunks,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            raw_results.append((mode, ranking, weights))

        # Additional timed full-batch iterations for stable p95 & throughput reporting.
        total_items_timed = len(base_records) * len(mode_chunks)
        t_bench_start = time.perf_counter()
        for _ in range(max(1, bench_batches)):
            t_iter = time.perf_counter()
            self._run_partitioned_pipeline(base_records, cutoff_ts, table_version, (base_records,))
            latencies_ms.append((time.perf_counter() - t_iter) * 1000.0)
            total_items_timed += len(base_records)
        elapsed_sec = max(time.perf_counter() - t_bench_start, 1e-6)
        throughput = float(len(base_records) * max(1, bench_batches)) / elapsed_sec

        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
        p95_ms = sorted_lat[p95_idx]

        _, baseline_rank, baseline_weights = raw_results[0]
        base_order = tuple(entry.habitat_bay for entry in baseline_rank.ranked_bays)
        scenarios: list[ParityScenarioResult] = []
        max_diff_all = 0.0

        for mode, rank, weights in raw_results:
            score_diff = abs(rank.global_mean_score - baseline_rank.global_mean_score)
            weight_diff = max(abs(a - b) for a, b in zip(weights, baseline_weights))
            mode_max_diff = max(score_diff, weight_diff)
            max_diff_all = max(max_diff_all, mode_max_diff)
            order = tuple(entry.habitat_bay for entry in rank.ranked_bays)
            passed = (
                rank.dyadic_digest == baseline_rank.dyadic_digest
                and rank.global_scaled_weighted_score == baseline_rank.global_scaled_weighted_score
                and order == base_order
                and mode_max_diff == 0.0
            )
            scenarios.append(
                ParityScenarioResult(
                    mode=mode,
                    active_count=rank.total_active_count,
                    global_mean_score=rank.global_mean_score,
                    global_scaled_score=rank.global_scaled_weighted_score,
                    max_abs_diff=mode_max_diff,
                    dyadic_digest=rank.dyadic_digest,
                    ranked_bay_order=order,
                    weights=weights,
                    passed=passed,
                )
            )

        mem_probe = self.probe_linear_memory(
            n_small=max(24, len(base_records)),
            n_large=max(96, len(base_records) * 4),
            cutoff_ts=cutoff_ts,
            table_version=table_version,
        )
        all_ok = all(item.passed for item in scenarios)
        return EquivBenchReport(
            baseline_digest=baseline_rank.dyadic_digest,
            scenarios=tuple(scenarios),
            all_parity_passed=all_ok,
            max_diff_across_modes=max_diff_all,
            throughput_items_per_sec=throughput,
            p95_ms=p95_ms,
            peak_memory_kb=mem_probe.peak_kb_large,
            memory_probe=mem_probe,
        )
