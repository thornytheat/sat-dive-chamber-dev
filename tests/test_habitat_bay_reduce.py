"""Unit tests for habitat_bay_reduce fixed-scale 10^12 dyadic-tree reduction."""

from __future__ import annotations

import random
import unittest

from sat_dive_chamber.habitat_bay_reduce import (
    HabitatBayReduceService,
    ScoredCandidate,
)


def _cand(
    idx: int,
    bay: str,
    suitability: float,
    tox_weight: float = 1.0,
    raw_score: float = 0.80,
) -> ScoredCandidate:
    return ScoredCandidate(
        record_id=f"{bay}|BELL-01|DIV-{idx:02d}|SH-1|{1000 + idx}",
        habitat_bay=bay,
        bell_id="BELL-01",
        crew_id=f"DIV-{idx:02d}",
        suitability_score=suitability,
        tox_weight=tox_weight,
        raw_slot_score=raw_score,
        feature_vector=(0.1 * idx, -0.05 * idx, 0.2, -0.1),
    )


class TestHabitatBayReduce(unittest.TestCase):
    """Verify strict bit-parity across reduction layouts and exact late retraction."""

    def setUp(self) -> None:
        self.svc = HabitatBayReduceService()

    def test_single_micro_full_shuffled_shard_bit_parity(self) -> None:
        cands = [
            _cand(1, "BAY-STBD-A", 0.771234567891, 1.0),
            _cand(2, "BAY-STBD-A", 0.654321987654, 1.0),
            _cand(3, "BAY-PORT-A", 0.881111222333, 0.75),
            _cand(4, "BAY-PORT-A", 0.729876543219, 0.75),
            _cand(5, "BAY-STBD-B", 0.692222333444, 1.0),
            _cand(6, "BAY-PORT-B", 0.543210987654, 0.50),
        ]
        full = self.svc.reduce_candidates(cands)

        # Single-item sequential merge
        single = self.svc.reduce_candidates(())
        for item in cands:
            single = self.svc.merge_rankings(single, self.svc.reduce_candidates((item,)))

        # Shuffled order
        rng = random.Random(42)
        shuffled = list(cands)
        rng.shuffle(shuffled)
        shuf_rank = self.svc.reduce_candidates(shuffled)

        # Micro-batches of size 2 merged in reverse order
        m1 = self.svc.reduce_candidates(cands[:2])
        m2 = self.svc.reduce_candidates(cands[2:4])
        m3 = self.svc.reduce_candidates(cands[4:])
        micro = self.svc.merge_rankings(self.svc.merge_rankings(m3, m1), m2)

        for variant in (single, shuf_rank, micro):
            self.assertEqual(variant.dyadic_digest, full.dyadic_digest)
            self.assertEqual(
                variant.global_scaled_weighted_score,
                full.global_scaled_weighted_score,
            )
            self.assertEqual(variant.global_mean_score, full.global_mean_score)
            self.assertEqual(
                [b.habitat_bay for b in variant.ranked_bays],
                [b.habitat_bay for b in full.ranked_bays],
            )

    def test_exact_late_bell_retraction_matches_clean_baseline(self) -> None:
        keep = [_cand(1, "BAY-STBD-A", 0.812345678901), _cand(2, "BAY-PORT-A", 0.734567890123)]
        late = [_cand(3, "BAY-STBD-A", 0.619876543211), _cand(4, "BAY-PORT-B", 0.512345678901)]

        baseline = self.svc.reduce_candidates(keep)
        combined = self.svc.reduce_candidates(keep + late)
        retracted = self.svc.retract_candidates(combined, late)

        self.assertEqual(retracted.dyadic_digest, baseline.dyadic_digest)
        self.assertEqual(
            retracted.global_scaled_weighted_score,
            baseline.global_scaled_weighted_score,
        )
        self.assertEqual(retracted.total_active_count, baseline.total_active_count)

    def test_zero_weight_quarantined_bay_safe_mean_zero(self) -> None:
        cands = [_cand(1, "BAY-TOX", 0.90, tox_weight=0.0)]
        res = self.svc.reduce_candidates(cands)
        self.assertEqual(res.global_mean_score, 0.0)
        self.assertEqual(res.bay_states["BAY-TOX"].mean_score(), 0.0)

    def test_dyadic_tree_sum_matches_exact_integer_sum(self) -> None:
        values = [self.svc.quantize(0.1 * i + 1e-9) for i in range(1, 18)]
        self.assertEqual(self.svc.dyadic_tree_sum(values), sum(values))
        self.assertEqual(self.svc.dyadic_tree_sum([]), 0)

    def test_deterministic_tie_breaking_by_bay_name(self) -> None:
        cands = [
            _cand(1, "BAY-Z", 0.80, tox_weight=1.0),
            _cand(2, "BAY-A", 0.80, tox_weight=1.0),
            _cand(3, "BAY-M", 0.80, tox_weight=1.0),
        ]
        res = self.svc.reduce_candidates(cands)
        self.assertEqual([b.habitat_bay for b in res.ranked_bays], ["BAY-A", "BAY-M", "BAY-Z"])

    def test_empty_reduction_produces_clean_empty_state(self) -> None:
        res = self.svc.reduce_candidates(())
        self.assertEqual(res.total_active_count, 0)
        self.assertEqual(res.global_mean_score, 0.0)
        self.assertEqual(res.ranked_bays, ())
        self.assertTrue(len(res.dyadic_digest) == 24)


if __name__ == "__main__":
    unittest.main()
