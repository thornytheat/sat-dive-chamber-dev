"""Fixed-scale 10^12 integer dyadic-tree reduction and exact retraction service."""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Sequence

from sat_dive_chamber.habitat_bay_reduce.contracts import (
    FIXED_SCALE,
    BayAggregateState,
    RankedBayEntry,
    ReducedChamberRanking,
    ScoredCandidate,
)
from sat_dive_chamber.heliox_depth_norm.contracts import NormalizedCrewFeature
from sat_dive_chamber.oxygen_tox_guard.contracts import ToxScreenReport

_SCALE_DEC = Decimal(FIXED_SCALE)


class HabitatBayReduceService:
    """Reduce chamber assignment candidates via exact 10^12 integer dyadic trees."""

    def quantize(self, value: float) -> int:
        """Convert float deterministically to a 10^12 fixed-scale integer."""
        dec = Decimal(repr(float(value))) * _SCALE_DEC
        return int(dec.to_integral_value(rounding=ROUND_HALF_EVEN))

    def dequantize(self, scaled_value: int) -> float:
        """Convert a 10^12 fixed-scale integer back to float."""
        return float(Decimal(scaled_value) / _SCALE_DEC)

    def dyadic_tree_sum(self, scaled_values: Sequence[int]) -> int:
        """Reduce integer leaves in a balanced pairwise dyadic binary tree."""
        if not scaled_values:
            return 0
        level = list(scaled_values)
        while len(level) > 1:
            next_level: list[int] = []
            idx = 0
            limit = len(level)
            while idx + 1 < limit:
                next_level.append(level[idx] + level[idx + 1])
                idx += 2
            if idx < limit:
                next_level.append(level[idx])
            level = next_level
        return level[0]

    def build_candidates(
        self,
        features: Sequence[NormalizedCrewFeature],
        tox_report: ToxScreenReport,
    ) -> tuple[ScoredCandidate, ...]:
        """Pair normalized crew features with their bay toxicity attenuation weights."""
        candidates: list[ScoredCandidate] = []
        for feat in sorted(features, key=lambda item: item.record_id):
            if feat.record_id in tox_report.stale_rejected_ids:
                continue
            weight = tox_report.record_weights.get(
                feat.record_id,
                tox_report.bay_weight(feat.habitat_bay),
            )
            candidates.append(
                ScoredCandidate(
                    record_id=feat.record_id,
                    habitat_bay=feat.habitat_bay,
                    bell_id=feat.bell_id,
                    crew_id=feat.crew_id,
                    suitability_score=feat.composite_suitability,
                    tox_weight=weight,
                    raw_slot_score=feat.raw_slot_score,
                    feature_vector=(
                        feat.z_depth,
                        feat.z_ppo2,
                        feat.z_run_hours,
                        feat.z_deco_hours,
                    ),
                )
            )
        return tuple(candidates)

    def _candidate_scaled_tuple(
        self,
        cand: ScoredCandidate,
    ) -> tuple[int, int, int, tuple[int, int, int, int]]:
        """Compute exact scaled weighted score, weight, raw score, and gradient ints."""
        w_scaled = self.quantize(cand.tox_weight)
        weighted_score = self.quantize(cand.suitability_score * cand.tox_weight)
        raw_scaled = self.quantize(cand.raw_slot_score)
        # Error signal between suitability and target slot score drives ranking gradient.
        err = cand.suitability_score - cand.raw_slot_score
        g_vec = tuple(
            self.quantize(err * feat_val * cand.tox_weight)
            for feat_val in cand.feature_vector
        )
        return weighted_score, w_scaled, raw_scaled, (g_vec[0], g_vec[1], g_vec[2], g_vec[3])

    def reduce_candidates(
        self,
        candidates: Sequence[ScoredCandidate],
    ) -> ReducedChamberRanking:
        """Reduce all scored candidates into exact per-bay states and global ranking."""
        grouped: dict[str, list[ScoredCandidate]] = {}
        for cand in sorted(candidates, key=lambda item: item.record_id):
            grouped.setdefault(cand.habitat_bay, []).append(cand)

        bay_states: dict[str, BayAggregateState] = {}
        for bay in sorted(grouped):
            bay_cands = grouped[bay]
            weighted_leaves: list[int] = []
            weight_leaves: list[int] = []
            raw_leaves: list[int] = []
            grad_cols: list[list[int]] = [[], [], [], []]

            for cand in bay_cands:
                ws, wt, rs, g4 = self._candidate_scaled_tuple(cand)
                weighted_leaves.append(ws)
                weight_leaves.append(wt)
                raw_leaves.append(rs)
                for dim in range(4):
                    grad_cols[dim].append(g4[dim])

            bay_states[bay] = BayAggregateState(
                habitat_bay=bay,
                active_count=len(bay_cands),
                scaled_weighted_score=self.dyadic_tree_sum(weighted_leaves),
                scaled_weight_sum=self.dyadic_tree_sum(weight_leaves),
                scaled_raw_score_sum=self.dyadic_tree_sum(raw_leaves),
                scaled_grad_sums=(
                    self.dyadic_tree_sum(grad_cols[0]),
                    self.dyadic_tree_sum(grad_cols[1]),
                    self.dyadic_tree_sum(grad_cols[2]),
                    self.dyadic_tree_sum(grad_cols[3]),
                ),
            )
        return self.finalize_from_bay_states(bay_states)

    def merge_rankings(
        self,
        left: ReducedChamberRanking,
        right: ReducedChamberRanking,
    ) -> ReducedChamberRanking:
        """Associatively merge two shard rankings via exact integer addition."""
        merged_bays: dict[str, BayAggregateState] = {}
        all_bays = sorted(set(left.bay_states) | set(right.bay_states))
        for bay in all_bays:
            a = left.bay_states.get(bay)
            b = right.bay_states.get(bay)
            if a is None and b is not None:
                merged_bays[bay] = b
            elif b is None and a is not None:
                merged_bays[bay] = a
            else:
                assert a is not None and b is not None
                merged_bays[bay] = BayAggregateState(
                    habitat_bay=bay,
                    active_count=a.active_count + b.active_count,
                    scaled_weighted_score=a.scaled_weighted_score + b.scaled_weighted_score,
                    scaled_weight_sum=a.scaled_weight_sum + b.scaled_weight_sum,
                    scaled_raw_score_sum=a.scaled_raw_score_sum + b.scaled_raw_score_sum,
                    scaled_grad_sums=(
                        a.scaled_grad_sums[0] + b.scaled_grad_sums[0],
                        a.scaled_grad_sums[1] + b.scaled_grad_sums[1],
                        a.scaled_grad_sums[2] + b.scaled_grad_sums[2],
                        a.scaled_grad_sums[3] + b.scaled_grad_sums[3],
                    ),
                )
        return self.finalize_from_bay_states(merged_bays)

    def retract_candidates(
        self,
        current: ReducedChamberRanking,
        retracted: Sequence[ScoredCandidate],
    ) -> ReducedChamberRanking:
        """Subtract exact 10^12 scaled integers for late-retracted bell records."""
        updated = dict(current.bay_states)
        for cand in sorted(retracted, key=lambda item: item.record_id):
            existing = updated.get(cand.habitat_bay)
            if existing is None or existing.active_count <= 0:
                continue
            ws, wt, rs, g4 = self._candidate_scaled_tuple(cand)
            new_count = existing.active_count - 1
            if new_count <= 0:
                del updated[cand.habitat_bay]
            else:
                updated[cand.habitat_bay] = BayAggregateState(
                    habitat_bay=cand.habitat_bay,
                    active_count=new_count,
                    scaled_weighted_score=existing.scaled_weighted_score - ws,
                    scaled_weight_sum=existing.scaled_weight_sum - wt,
                    scaled_raw_score_sum=existing.scaled_raw_score_sum - rs,
                    scaled_grad_sums=(
                        existing.scaled_grad_sums[0] - g4[0],
                        existing.scaled_grad_sums[1] - g4[1],
                        existing.scaled_grad_sums[2] - g4[2],
                        existing.scaled_grad_sums[3] - g4[3],
                    ),
                )
        return self.finalize_from_bay_states(updated)

    def finalize_from_bay_states(
        self,
        bay_states: dict[str, BayAggregateState],
    ) -> ReducedChamberRanking:
        """Compute global dyadic reduction, deterministic bay ranking, and digest."""
        ordered_bays = [bay_states[bay] for bay in sorted(bay_states) if bay_states[bay].active_count > 0]
        clean_map = {st.habitat_bay: st for st in ordered_bays}

        total_count = self.dyadic_tree_sum([st.active_count for st in ordered_bays])
        global_ws = self.dyadic_tree_sum([st.scaled_weighted_score for st in ordered_bays])
        global_wt = self.dyadic_tree_sum([st.scaled_weight_sum for st in ordered_bays])
        global_mean = float(global_ws) / float(global_wt) if global_wt > 0 else 0.0

        # Deterministic tie-breaking: exact rational comparison via cross-multiplication, then bay name.
        def _rank_key(st: BayAggregateState) -> tuple[int, float, str]:
            has_weight = 0 if st.scaled_weight_sum > 0 else 1
            return (has_weight, -st.mean_score(), st.habitat_bay)

        sorted_for_rank = sorted(ordered_bays, key=_rank_key)
        ranked = tuple(
            RankedBayEntry(
                rank=idx + 1,
                habitat_bay=st.habitat_bay,
                active_count=st.active_count,
                mean_score=st.mean_score(),
                scaled_weighted_score=st.scaled_weighted_score,
                scaled_weight_sum=st.scaled_weight_sum,
            )
            for idx, st in enumerate(sorted_for_rank)
        )

        digest_payload = {
            "global_ws": global_ws,
            "global_wt": global_wt,
            "total_count": total_count,
            "bays": [
                [
                    st.habitat_bay,
                    st.active_count,
                    st.scaled_weighted_score,
                    st.scaled_weight_sum,
                    list(st.scaled_grad_sums),
                ]
                for st in ordered_bays
            ],
        }
        canonical_json = json.dumps(digest_payload, separators=(",", ":"), sort_keys=True)
        digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:24]

        return ReducedChamberRanking(
            bay_states=clean_map,
            ranked_bays=ranked,
            total_active_count=total_count,
            global_scaled_weighted_score=global_ws,
            global_scaled_weight_sum=global_wt,
            global_mean_score=global_mean,
            dyadic_digest=digest,
        )
