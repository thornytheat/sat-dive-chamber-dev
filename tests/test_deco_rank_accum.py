"""Unit tests for deco_rank_accum micro-batch gradients, L2 cap, decay, and fencing."""

from __future__ import annotations

import math
import unittest

from sat_dive_chamber.deco_rank_accum import AccumPolicy, DecoRankAccumService
from sat_dive_chamber.habitat_bay_reduce import (
    HabitatBayReduceService,
    ScoredCandidate,
)


def _cand(idx: int, suit: float, raw: float, vec: tuple[float, float, float, float]) -> ScoredCandidate:
    return ScoredCandidate(
        record_id=f"BAY-A|BELL-1|DIV-{idx:02d}|SH-1|{1000 + idx}",
        habitat_bay="BAY-A",
        bell_id="BELL-1",
        crew_id=f"DIV-{idx:02d}",
        suitability_score=suit,
        tox_weight=1.0,
        raw_slot_score=raw,
        feature_vector=vec,
    )


class TestDecoRankAccum(unittest.TestCase):
    """Verify micro-batch gradient invariance, L2 clipping, decay, and version fencing."""

    def setUp(self) -> None:
        self.reducer = HabitatBayReduceService()

    def test_micro_batch_accumulation_matches_full_batch_weights(self) -> None:
        cands = [
            _cand(1, 0.72, 0.88, (0.4, -0.2, 0.3, 0.1)),
            _cand(2, 0.65, 0.79, (-0.3, 0.5, -0.1, 0.2)),
            _cand(3, 0.81, 0.68, (0.2, 0.1, -0.4, -0.3)),
            _cand(4, 0.55, 0.84, (-0.5, -0.2, 0.6, 0.4)),
        ]
        full_svc = DecoRankAccumService(AccumPolicy(), initial_table_version=3)
        full_rank = self.reducer.reduce_candidates(cands)
        full_svc.accumulate_micro_batch(full_rank, table_version=3)
        full_res = full_svc.flush_step(expected_table_version=3)

        micro_svc = DecoRankAccumService(AccumPolicy(), initial_table_version=3)
        for item in cands:
            micro_svc.accumulate_micro_batch(
                self.reducer.reduce_candidates((item,)),
                table_version=3,
            )
        micro_res = micro_svc.flush_step(expected_table_version=3)

        self.assertTrue(full_res.applied and micro_res.applied)
        self.assertEqual(full_res.weights, micro_res.weights)
        self.assertEqual(full_res.clipped_grad_norm, micro_res.clipped_grad_norm)

    def test_l2_norm_cap_bounds_extreme_gradient_vector(self) -> None:
        svc = DecoRankAccumService(AccumPolicy(l2_norm_cap=1.2), initial_table_version=3)
        cands = [_cand(1, 100.0, 0.0, (50.0, -40.0, 30.0, 20.0))]
        svc.accumulate_micro_batch(self.reducer.reduce_candidates(cands), table_version=3)
        res = svc.flush_step(expected_table_version=3)
        self.assertTrue(res.applied)
        self.assertGreater(res.raw_grad_norm, 1.2)
        self.assertLessEqual(res.clipped_grad_norm, 1.2 + 1e-9)
        self.assertTrue(all(math.isfinite(w) for w in res.weights))

    def test_saturation_tour_decay_schedule_monotone_with_floor(self) -> None:
        policy = AccumPolicy(base_learning_rate=0.10, tour_decay_rate=0.25, min_lr_floor=0.01)
        svc = DecoRankAccumService(policy, initial_table_version=3)
        lr0 = svc.scheduled_learning_rate(0)
        lr4 = svc.scheduled_learning_rate(4)
        lr_far = svc.scheduled_learning_rate(500)
        self.assertAlmostEqual(lr0, 0.10, places=9)
        self.assertLess(lr4, lr0)
        self.assertAlmostEqual(lr_far, 0.01, places=9)

    def test_stale_table_version_fencing_blocks_gradient_pollution(self) -> None:
        svc = DecoRankAccumService(AccumPolicy(), initial_table_version=3)
        cands = [_cand(1, 0.50, 0.90, (1.0, 1.0, 1.0, 1.0))]
        rank = self.reducer.reduce_candidates(cands)

        rejected = svc.accumulate_micro_batch(rank, table_version=2)
        self.assertFalse(rejected.applied)
        self.assertIn("stale_table_version", rejected.rejection_reason)
        self.assertEqual(svc.state.pending_sample_count, 0)
        self.assertEqual(svc.state.pending_scaled_grads, (0, 0, 0, 0))

    def test_reset_for_rollback_purges_unflushed_micro_batch_buffers(self) -> None:
        svc = DecoRankAccumService(AccumPolicy(), initial_table_version=3)
        rank = self.reducer.reduce_candidates([_cand(1, 0.4, 0.9, (0.5, 0.5, 0.5, 0.5))])
        svc.accumulate_micro_batch(rank, table_version=3)
        self.assertEqual(svc.state.pending_sample_count, 1)

        restored_weights = (0.31, 0.24, 0.21, 0.24)
        svc.reset_for_rollback(
            restored_table_version=2,
            restored_weights=restored_weights,
            restored_step_index=1,
        )
        self.assertEqual(svc.state.table_version, 2)
        self.assertEqual(svc.state.weights, restored_weights)
        self.assertEqual(svc.state.pending_sample_count, 0)
        self.assertEqual(svc.state.pending_scaled_grads, (0, 0, 0, 0))

    def test_advance_table_version_rejects_non_increasing_version(self) -> None:
        svc = DecoRankAccumService(AccumPolicy(), initial_table_version=3)
        with self.assertRaises(ValueError):
            svc.advance_table_version(3)
        svc.advance_table_version(4)
        self.assertEqual(svc.state.table_version, 4)


if __name__ == "__main__":
    unittest.main()
