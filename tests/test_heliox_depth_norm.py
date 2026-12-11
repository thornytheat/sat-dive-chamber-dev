"""Unit tests for heliox_depth_norm shifted moments and CNS weighting."""

from __future__ import annotations

import math
import unittest

from sat_dive_chamber.diver_bell_intake import BellRunRecord
from sat_dive_chamber.heliox_depth_norm import (
    HelioxDepthNormService,
    NormalizationPolicy,
)


def _rec(
    crew_id: str,
    depth: float,
    ppo2: float = 0.45,
    run_h: float = 5.0,
    deco_h: float = 15.0,
    cns: float = 30.0,
) -> BellRunRecord:
    return BellRunRecord(
        dive_shift_id="SH-N",
        bell_id="BELL-1",
        habitat_bay="BAY-STBD-A",
        crew_id=crew_id,
        event_ts=1000,
        storage_depth_bar=depth,
        ppo2_bar=ppo2,
        bell_run_hours=run_h,
        cum_deco_hours=deco_h,
        cns_load_pct=cns,
        co2_scrub_ppm=330.0,
        chamber_slot_score=0.85,
        table_version=3,
    )


class TestHelioxDepthNorm(unittest.TestCase):
    """Verify cancellation-safe moments, shard merge parity, and extreme CNS handling."""

    def setUp(self) -> None:
        self.svc = HelioxDepthNormService(NormalizationPolicy())

    def test_large_offset_depth_cancellation_safety(self) -> None:
        base = 1e9
        recs = [
            _rec("DIV-1", base + 1.0),
            _rec("DIV-2", base + 2.0),
            _rec("DIV-3", base + 3.0),
        ]
        stats = self.svc.compute_stats(recs, habitat_bay="BAY-STBD-A")
        expected_std = math.sqrt(2.0 / 3.0)
        self.assertAlmostEqual(stats.mean_depth, base + 2.0, places=5)
        self.assertAlmostEqual(stats.std_depth, expected_std, places=10)
        feats = self.svc.transform_records(recs, stats)
        self.assertAlmostEqual(feats[0].z_depth, -1.0 / expected_std, places=9)
        self.assertAlmostEqual(feats[1].z_depth, 0.0, places=9)
        self.assertAlmostEqual(feats[2].z_depth, 1.0 / expected_std, places=9)

    def test_zero_variance_and_empty_bay_guard(self) -> None:
        empty_stats = self.svc.compute_stats([], habitat_bay="BAY-EMPTY")
        self.assertEqual(empty_stats.count, 0)
        self.assertEqual(empty_stats.std_depth, 0.0)
        self.assertEqual(self.svc.transform_records([], empty_stats), ())

        const_recs = [_rec("DIV-1", 20.0), _rec("DIV-2", 20.0), _rec("DIV-3", 20.0)]
        const_stats = self.svc.compute_stats(const_recs, habitat_bay="BAY-CONST")
        self.assertIn("storage_depth_bar", const_stats.zero_variance_fields)
        feats = self.svc.transform_records(const_recs, const_stats)
        for feat in feats:
            self.assertEqual(feat.z_depth, 0.0)
            self.assertTrue(math.isfinite(feat.composite_suitability))

    def test_merge_stats_associative_and_order_invariant(self) -> None:
        recs = [
            _rec("DIV-1", 18.2, 0.41, 4.5, 12.0),
            _rec("DIV-2", 21.7, 0.47, 6.2, 19.5),
            _rec("DIV-3", 19.4, 0.44, 5.1, 15.8),
            _rec("DIV-4", 24.9, 0.52, 7.0, 25.1),
            _rec("DIV-5", 17.5, 0.40, 4.0, 11.2),
        ]
        full_stats = self.svc.compute_stats(recs)
        left_stats = self.svc.compute_stats(recs[:2])
        right_stats = self.svc.compute_stats(recs[2:])
        merged = self.svc.merge_stats(right_stats, left_stats)

        self.assertEqual(full_stats.count, merged.count)
        self.assertEqual(full_stats.mean_depth, merged.mean_depth)
        self.assertEqual(full_stats.std_depth, merged.std_depth)
        self.assertEqual(full_stats.mean_deco_hours, merged.mean_deco_hours)
        self.assertEqual(full_stats.std_deco_hours, merged.std_deco_hours)

    def test_extreme_cns_confidence_weight_stays_finite(self) -> None:
        for val in (-5000.0, -500.0, 0.0, 50.0, 500.0, 5000.0, 1e6):
            w = self.svc.cns_confidence_weight(val)
            self.assertTrue(math.isfinite(w))
            self.assertGreater(w, 0.0)
            self.assertLessEqual(w, 1.0)
        self.assertGreater(self.svc.cns_confidence_weight(10.0), self.svc.cns_confidence_weight(90.0))

    def test_extreme_cns_batch_distribution_sums_to_one(self) -> None:
        dist = self.svc.normalize_batch_cns_distribution([-1e5, -1e5 + 10.0, 1e5])
        self.assertEqual(len(dist), 3)
        for prob in dist:
            self.assertTrue(math.isfinite(prob))
            self.assertGreaterEqual(prob, 0.0)
        self.assertAlmostEqual(sum(dist), 1.0, places=10)

    def test_transform_penalizes_higher_cns_and_excess_fatigue(self) -> None:
        recs = [
            _rec("DIV-CALM", 18.0, 0.42, 4.0, 12.0, cns=15.0),
            _rec("DIV-TIRED", 26.0, 0.56, 7.5, 29.0, cns=82.0),
        ]
        stats = self.svc.compute_stats(recs)
        feats = {f.crew_id: f for f in self.svc.transform_records(recs, stats)}
        self.assertGreater(
            feats["DIV-CALM"].composite_suitability,
            feats["DIV-TIRED"].composite_suitability,
        )


if __name__ == "__main__":
    unittest.main()
