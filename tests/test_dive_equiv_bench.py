"""Unit tests for dive_equiv_bench 6-mode parity suite and O(N) memory probe."""

from __future__ import annotations

import unittest

from sat_dive_chamber.dive_equiv_bench import DiveEquivBenchService


class TestDiveEquivBench(unittest.TestCase):
    """Verify exact numerical parity across all 6 execution modes and linear memory."""

    def setUp(self) -> None:
        self.svc = DiveEquivBenchService()

    def test_synthetic_workload_is_deterministic_for_seed(self) -> None:
        a = self.svc.generate_synthetic_workload(num_items=20, seed=99)
        b = self.svc.generate_synthetic_workload(num_items=20, seed=99)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 20)

    def test_six_mode_parity_suite_zero_diff_and_matching_digest(self) -> None:
        workload = self.svc.generate_synthetic_workload(num_items=24, table_version=3, seed=123)
        report = self.svc.run_parity_suite(
            records=workload,
            table_version=3,
            micro_batch_size=3,
            bench_batches=2,
        )
        self.assertTrue(report.all_parity_passed)
        self.assertEqual(report.max_diff_across_modes, 0.0)
        modes = [s.mode for s in report.scenarios]
        self.assertEqual(modes, ["full", "single", "micro", "shuffled", "multi_bay", "padded"])
        digests = {s.dyadic_digest for s in report.scenarios}
        self.assertEqual(len(digests), 1)

    def test_padded_mode_matches_clean_full_mode_weights(self) -> None:
        workload = self.svc.generate_synthetic_workload(num_items=16, table_version=3, seed=55)
        report = self.svc.run_parity_suite(records=workload, table_version=3, bench_batches=1)
        by_mode = {s.mode: s for s in report.scenarios}
        self.assertEqual(by_mode["full"].weights, by_mode["padded"].weights)
        self.assertEqual(by_mode["full"].active_count, by_mode["padded"].active_count)

    def test_tracemalloc_memory_probe_is_linear(self) -> None:
        probe = self.svc.probe_linear_memory(n_small=30, n_large=120, table_version=3)
        self.assertTrue(probe.linear_ok)
        self.assertGreater(probe.peak_kb_small, 0.0)
        self.assertGreater(probe.peak_kb_large, 0.0)

    def test_report_serialization_contains_latency_and_throughput(self) -> None:
        report = self.svc.run_parity_suite(
            records=self.svc.generate_synthetic_workload(num_items=12, table_version=3),
            table_version=3,
            bench_batches=2,
        )
        data = report.to_dict()
        self.assertGreater(data["throughput_items_per_sec"], 0.0)
        self.assertGreaterEqual(data["p95_ms"], 0.0)
        self.assertIn("memory_probe", data)
        self.assertEqual(len(data["scenarios"]), 6)

    def test_empty_workload_parity_suite_safe(self) -> None:
        report = self.svc.run_parity_suite(records=(), table_version=3, bench_batches=1)
        self.assertTrue(report.all_parity_passed)
        self.assertEqual(report.max_diff_across_modes, 0.0)


if __name__ == "__main__":
    unittest.main()
