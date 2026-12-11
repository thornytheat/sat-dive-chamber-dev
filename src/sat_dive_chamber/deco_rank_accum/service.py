"""Micro-batch ranking gradient accumulation with L2 cap, decay, and version fencing."""

from __future__ import annotations

import math
from decimal import Decimal

from sat_dive_chamber.deco_rank_accum.contracts import (
    DEFAULT_WEIGHTS,
    AccumPolicy,
    AccumStepResult,
    RankingModelState,
)
from sat_dive_chamber.habitat_bay_reduce.contracts import (
    FIXED_SCALE,
    ReducedChamberRanking,
)

_SCALE_DEC = Decimal(FIXED_SCALE)


class DecoRankAccumService:
    """Accumulate micro-batch ranking gradients with strict diving-table fencing."""

    def __init__(
        self,
        policy: AccumPolicy | None = None,
        initial_table_version: int = 1,
        initial_weights: tuple[float, float, float, float] = DEFAULT_WEIGHTS,
    ) -> None:
        self._policy = policy or AccumPolicy()
        self._state = RankingModelState(
            table_version=initial_table_version,
            step_index=0,
            weights=initial_weights,
            pending_scaled_grads=(0, 0, 0, 0),
            pending_sample_count=0,
            pending_micro_batches=0,
            last_clipped_norm=0.0,
            last_decayed_lr=self._policy.base_learning_rate,
        )

    @property
    def policy(self) -> AccumPolicy:
        """Return active accumulation policy."""
        return self._policy

    @property
    def state(self) -> RankingModelState:
        """Return current immutable model and buffer snapshot."""
        return self._state

    def scheduled_learning_rate(self, step_index: int) -> float:
        """Compute deterministic saturation-tour decayed learning rate."""
        p = self._policy
        denom = 1.0 + (p.tour_decay_rate * float(max(0, step_index)))
        decayed = p.base_learning_rate / denom
        return max(p.min_lr_floor, decayed)

    def clip_l2_vector(
        self,
        grads: tuple[float, float, float, float],
    ) -> tuple[tuple[float, float, float, float], float, float]:
        """Apply overflow-safe L2 norm cap to a 4-D gradient vector."""
        raw_norm = math.hypot(*grads)
        if not math.isfinite(raw_norm) or raw_norm <= 0.0:
            return (0.0, 0.0, 0.0, 0.0), 0.0, 0.0
        cap = self._policy.l2_norm_cap
        if raw_norm <= cap:
            return grads, raw_norm, raw_norm
        scale = cap / raw_norm
        clipped = (
            grads[0] * scale,
            grads[1] * scale,
            grads[2] * scale,
            grads[3] * scale,
        )
        return clipped, raw_norm, math.hypot(*clipped)

    def _extract_scaled_grads(
        self,
        ranking: ReducedChamberRanking,
    ) -> tuple[int, int, int, int]:
        """Sum exact 10^12 scaled gradient integers across all active bays."""
        g0 = 0
        g1 = 0
        g2 = 0
        g3 = 0
        for bay in sorted(ranking.bay_states):
            st = ranking.bay_states[bay]
            g0 += st.scaled_grad_sums[0]
            g1 += st.scaled_grad_sums[1]
            g2 += st.scaled_grad_sums[2]
            g3 += st.scaled_grad_sums[3]
        return (g0, g1, g2, g3)

    def accumulate_micro_batch(
        self,
        ranking: ReducedChamberRanking,
        table_version: int,
    ) -> AccumStepResult:
        """Add one micro-batch's exact scaled gradients into the pending buffer."""
        cur = self._state
        if table_version != cur.table_version:
            return AccumStepResult(
                applied=False,
                table_version=cur.table_version,
                step_index=cur.step_index,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                decayed_lr=self.scheduled_learning_rate(cur.step_index),
                weights=cur.weights,
                rejection_reason=(
                    f"stale_table_version: got {table_version}, expected {cur.table_version}"
                ),
            )
        if ranking.total_active_count <= 0:
            return AccumStepResult(
                applied=False,
                table_version=cur.table_version,
                step_index=cur.step_index,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                decayed_lr=self.scheduled_learning_rate(cur.step_index),
                weights=cur.weights,
                rejection_reason="empty_micro_batch",
            )

        delta = self._extract_scaled_grads(ranking)
        new_pending = (
            cur.pending_scaled_grads[0] + delta[0],
            cur.pending_scaled_grads[1] + delta[1],
            cur.pending_scaled_grads[2] + delta[2],
            cur.pending_scaled_grads[3] + delta[3],
        )
        self._state = RankingModelState(
            table_version=cur.table_version,
            step_index=cur.step_index,
            weights=cur.weights,
            pending_scaled_grads=new_pending,
            pending_sample_count=cur.pending_sample_count + ranking.total_active_count,
            pending_micro_batches=cur.pending_micro_batches + 1,
            last_clipped_norm=cur.last_clipped_norm,
            last_decayed_lr=cur.last_decayed_lr,
        )
        return AccumStepResult(
            applied=True,
            table_version=cur.table_version,
            step_index=cur.step_index,
            raw_grad_norm=0.0,
            clipped_grad_norm=0.0,
            decayed_lr=self.scheduled_learning_rate(cur.step_index),
            weights=cur.weights,
            rejection_reason="",
        )

    def flush_step(self, expected_table_version: int | None = None) -> AccumStepResult:
        """Normalize pending gradients by sample count, clip L2, and step weights."""
        cur = self._state
        if expected_table_version is not None and expected_table_version != cur.table_version:
            return AccumStepResult(
                applied=False,
                table_version=cur.table_version,
                step_index=cur.step_index,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                decayed_lr=self.scheduled_learning_rate(cur.step_index),
                weights=cur.weights,
                rejection_reason=(
                    f"flush_version_mismatch: got {expected_table_version}, "
                    f"expected {cur.table_version}"
                ),
            )
        if cur.pending_sample_count <= 0:
            return AccumStepResult(
                applied=False,
                table_version=cur.table_version,
                step_index=cur.step_index,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                decayed_lr=self.scheduled_learning_rate(cur.step_index),
                weights=cur.weights,
                rejection_reason="no_pending_gradients",
            )

        denom = Decimal(cur.pending_sample_count) * _SCALE_DEC
        avg_grads = (
            float(Decimal(cur.pending_scaled_grads[0]) / denom),
            float(Decimal(cur.pending_scaled_grads[1]) / denom),
            float(Decimal(cur.pending_scaled_grads[2]) / denom),
            float(Decimal(cur.pending_scaled_grads[3]) / denom),
        )
        clipped, raw_norm, clipped_norm = self.clip_l2_vector(avg_grads)
        lr = self.scheduled_learning_rate(cur.step_index)
        wd = self._policy.weight_decay

        updated_weights = (
            round(cur.weights[0] * (1.0 - wd) - lr * clipped[0], 12),
            round(cur.weights[1] * (1.0 - wd) - lr * clipped[1], 12),
            round(cur.weights[2] * (1.0 - wd) - lr * clipped[2], 12),
            round(cur.weights[3] * (1.0 - wd) - lr * clipped[3], 12),
        )
        next_step = cur.step_index + 1
        self._state = RankingModelState(
            table_version=cur.table_version,
            step_index=next_step,
            weights=updated_weights,
            pending_scaled_grads=(0, 0, 0, 0),
            pending_sample_count=0,
            pending_micro_batches=0,
            last_clipped_norm=clipped_norm,
            last_decayed_lr=lr,
        )
        return AccumStepResult(
            applied=True,
            table_version=cur.table_version,
            step_index=next_step,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            decayed_lr=lr,
            weights=updated_weights,
            rejection_reason="",
        )

    def advance_table_version(self, new_table_version: int) -> RankingModelState:
        """Advance diving-table fence and purge any unflushed gradients."""
        if new_table_version <= self._state.table_version:
            raise ValueError("new_table_version must strictly exceed current table_version")
        cur = self._state
        self._state = RankingModelState(
            table_version=new_table_version,
            step_index=cur.step_index,
            weights=cur.weights,
            pending_scaled_grads=(0, 0, 0, 0),
            pending_sample_count=0,
            pending_micro_batches=0,
            last_clipped_norm=cur.last_clipped_norm,
            last_decayed_lr=cur.last_decayed_lr,
        )
        return self._state

    def reset_for_rollback(
        self,
        restored_table_version: int,
        restored_weights: tuple[float, float, float, float],
        restored_step_index: int,
    ) -> RankingModelState:
        """Isolate accumulator on vault rollback by dropping stale buffered gradients."""
        self._state = RankingModelState(
            table_version=restored_table_version,
            step_index=restored_step_index,
            weights=restored_weights,
            pending_scaled_grads=(0, 0, 0, 0),
            pending_sample_count=0,
            pending_micro_batches=0,
            last_clipped_norm=0.0,
            last_decayed_lr=self.scheduled_learning_rate(restored_step_index),
        )
        return self._state

    def restore_state(
        self,
        table_version: int,
        step_index: int,
        weights: tuple[float, float, float, float],
    ) -> RankingModelState:
        """Restore a persisted model state on process restart.

        Pending micro-batch gradients are always cleared: only flushed steps are
        checkpointed, so an interrupted process resumes at the last committed step
        with the same learning-rate cadence a continuous run would have reached.
        """
        self._state = RankingModelState(
            table_version=int(table_version),
            step_index=int(step_index),
            weights=(
                float(weights[0]),
                float(weights[1]),
                float(weights[2]),
                float(weights[3]),
            ),
            pending_scaled_grads=(0, 0, 0, 0),
            pending_sample_count=0,
            pending_micro_batches=0,
            last_clipped_norm=0.0,
            last_decayed_lr=self.scheduled_learning_rate(int(step_index)),
        )
        return self._state
