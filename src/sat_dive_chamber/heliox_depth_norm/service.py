"""Shifted centered moment standardization and extreme-CNS safe weighting service."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Sequence

from sat_dive_chamber.diver_bell_intake.contracts import BellRunRecord
from sat_dive_chamber.heliox_depth_norm.contracts import (
    DepthFeatureStats,
    MomentBucket,
    NormalizationPolicy,
    NormalizedCrewFeature,
)

_HIGH_PREC = 34


class HelioxDepthNormService:
    """Standardize saturation diving features without cancellation or overflow."""

    def __init__(self, policy: NormalizationPolicy | None = None) -> None:
        self._policy = policy or NormalizationPolicy()

    @property
    def policy(self) -> NormalizationPolicy:
        """Return active normalization policy."""
        return self._policy

    def _to_dec(self, value: float) -> Decimal:
        """Convert float deterministically to Decimal using shortest exact repr."""
        return Decimal(repr(float(value)))

    def empty_bucket(self) -> MomentBucket:
        """Return neutral empty moment accumulator."""
        zero = Decimal("0")
        return MomentBucket(count=0, anchor=zero, sum_delta=zero, sum_sq_delta=zero)

    def build_moment_bucket(self, values: Sequence[float]) -> MomentBucket:
        """Compute shifted centered sums anchored at the canonical minimum value."""
        if not values:
            return self.empty_bucket()
        with localcontext() as ctx:
            ctx.prec = _HIGH_PREC
            dec_vals = sorted(self._to_dec(v) for v in values)
            anchor = dec_vals[0]
            sum_delta = Decimal("0")
            sum_sq = Decimal("0")
            for item in dec_vals:
                delta = item - anchor
                sum_delta += delta
                sum_sq += delta * delta
            return MomentBucket(
                count=len(dec_vals),
                anchor=anchor,
                sum_delta=sum_delta,
                sum_sq_delta=sum_sq,
            )

    def merge_buckets(self, left: MomentBucket, right: MomentBucket) -> MomentBucket:
        """Associatively rebase and merge two shifted moment buckets."""
        if left.count == 0:
            return right
        if right.count == 0:
            return left
        with localcontext() as ctx:
            ctx.prec = _HIGH_PREC
            new_anchor = left.anchor if left.anchor <= right.anchor else right.anchor
            total_count = left.count + right.count
            sum_d = Decimal("0")
            sum_sq = Decimal("0")
            for bucket in (left, right):
                shift = bucket.anchor - new_anchor
                n_dec = Decimal(bucket.count)
                rebased_sum = bucket.sum_delta + (n_dec * shift)
                rebased_sq = (
                    bucket.sum_sq_delta
                    + (Decimal("2") * shift * bucket.sum_delta)
                    + (n_dec * shift * shift)
                )
                sum_d += rebased_sum
                sum_sq += rebased_sq
            return MomentBucket(
                count=total_count,
                anchor=new_anchor,
                sum_delta=sum_d,
                sum_sq_delta=sum_sq,
            )

    def compute_stats(
        self,
        records: Sequence[BellRunRecord],
        habitat_bay: str = "ALL",
    ) -> DepthFeatureStats:
        """Compute cancellation-safe moments for a habitat bay or full batch."""
        depth_b = self.build_moment_bucket([r.storage_depth_bar for r in records])
        ppo2_b = self.build_moment_bucket([r.ppo2_bar for r in records])
        run_b = self.build_moment_bucket([r.bell_run_hours for r in records])
        deco_b = self.build_moment_bucket([r.cum_deco_hours for r in records])
        return self._stats_from_buckets(
            habitat_bay=habitat_bay,
            depth_b=depth_b,
            ppo2_b=ppo2_b,
            run_b=run_b,
            deco_b=deco_b,
        )

    def merge_stats(
        self,
        left: DepthFeatureStats,
        right: DepthFeatureStats,
        habitat_bay: str = "ALL",
    ) -> DepthFeatureStats:
        """Merge two precomputed feature statistics objects identically."""
        return self._stats_from_buckets(
            habitat_bay=habitat_bay,
            depth_b=self.merge_buckets(left.depth_bucket, right.depth_bucket),
            ppo2_b=self.merge_buckets(left.ppo2_bucket, right.ppo2_bucket),
            run_b=self.merge_buckets(left.run_bucket, right.run_bucket),
            deco_b=self.merge_buckets(left.deco_bucket, right.deco_bucket),
        )

    def _stats_from_buckets(
        self,
        habitat_bay: str,
        depth_b: MomentBucket,
        ppo2_b: MomentBucket,
        run_b: MomentBucket,
        deco_b: MomentBucket,
    ) -> DepthFeatureStats:
        """Materialize float means, guarded standard deviations, and zero flags."""
        floor = Decimal(repr(self._policy.variance_floor))
        zero_fields: list[str] = []

        def _extract(name: str, bucket: MomentBucket) -> tuple[float, float]:
            with localcontext() as ctx:
                ctx.prec = _HIGH_PREC
                mean_d = bucket.mean_decimal()
                var_d = bucket.variance_decimal()
                if bucket.count == 0 or var_d <= floor:
                    zero_fields.append(name)
                    return float(mean_d), 0.0
                return float(mean_d), float(var_d.sqrt())

        mean_depth, std_depth = _extract("storage_depth_bar", depth_b)
        mean_ppo2, std_ppo2 = _extract("ppo2_bar", ppo2_b)
        mean_run, std_run = _extract("bell_run_hours", run_b)
        mean_deco, std_deco = _extract("cum_deco_hours", deco_b)

        return DepthFeatureStats(
            habitat_bay=habitat_bay,
            count=depth_b.count,
            mean_depth=mean_depth,
            std_depth=std_depth,
            mean_ppo2=mean_ppo2,
            std_ppo2=std_ppo2,
            mean_run_hours=mean_run,
            std_run_hours=std_run,
            mean_deco_hours=mean_deco,
            std_deco_hours=std_deco,
            zero_variance_fields=tuple(zero_fields),
            depth_bucket=depth_b,
            ppo2_bucket=ppo2_b,
            run_bucket=run_b,
            deco_bucket=deco_b,
        )

    def safe_z_score(self, value: float, bucket: MomentBucket) -> float:
        """Compute guarded z-score using exact shifted difference before dividing."""
        if bucket.count <= 1:
            return 0.0
        floor = Decimal(repr(self._policy.variance_floor))
        with localcontext() as ctx:
            ctx.prec = _HIGH_PREC
            var_d = bucket.variance_decimal()
            if var_d <= floor:
                return 0.0
            mean_d = bucket.mean_decimal()
            diff = self._to_dec(value) - mean_d
            z_val = float(diff / var_d.sqrt())
        cap = self._policy.max_z_clip
        if z_val > cap:
            return cap
        if z_val < -cap:
            return -cap
        return z_val

    def cns_confidence_weight(self, cns_load_pct: float) -> float:
        """Compute overflow/underflow-safe confidence weight in (0, 1] for CNS load."""
        temp = max(self._policy.cns_temperature, 1e-6)
        # Higher CNS oxygen load reduces assignment confidence via shifted sigmoid.
        logit = -(float(cns_load_pct) - 50.0) / temp
        if logit >= 0.0:
            exp_neg = math.exp(-min(logit, 700.0))
            return 1.0 / (1.0 + exp_neg)
        exp_pos = math.exp(max(logit, -700.0))
        weight = exp_pos / (1.0 + exp_pos)
        return max(weight, 1e-12)

    def normalize_batch_cns_distribution(self, cns_loads: Sequence[float]) -> tuple[float, ...]:
        """Compute max-shifted log-domain normalized weights across extreme CNS loads."""
        if not cns_loads:
            return ()
        temp = max(self._policy.cns_temperature, 1e-6)
        logits = [-float(val) / temp for val in cns_loads]
        max_logit = max(logits)
        shifted_exps = [math.exp(max(logit - max_logit, -700.0)) for logit in logits]
        denom = sum(shifted_exps)
        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / float(len(cns_loads))
            return tuple(uniform for _ in cns_loads)
        return tuple(val / denom for val in shifted_exps)

    def transform_records(
        self,
        records: Sequence[BellRunRecord],
        stats: DepthFeatureStats,
    ) -> tuple[NormalizedCrewFeature, ...]:
        """Standardize ordered bell-run records against supplied shifted stats."""
        if not records:
            return ()
        ordered = sorted(records, key=lambda item: item.canonical_key())
        p = self._policy
        features: list[NormalizedCrewFeature] = []
        for rec in ordered:
            z_d = self.safe_z_score(rec.storage_depth_bar, stats.depth_bucket)
            z_o = self.safe_z_score(rec.ppo2_bar, stats.ppo2_bucket)
            z_r = self.safe_z_score(rec.bell_run_hours, stats.run_bucket)
            z_c = self.safe_z_score(rec.cum_deco_hours, stats.deco_bucket)
            conf = self.cns_confidence_weight(rec.cns_load_pct)

            # Penalize excess depth/ppo2/run/deco fatigue relative to nominal bay profile.
            fatigue_term = (
                p.depth_weight * abs(z_d)
                + p.ppo2_weight * max(0.0, z_o)
                + p.run_hours_weight * max(0.0, z_r)
                + p.deco_hours_weight * max(0.0, z_c)
            )
            suitability = (rec.chamber_slot_score * conf) / (1.0 + 0.15 * fatigue_term)
            features.append(
                NormalizedCrewFeature(
                    record_id=rec.record_id(),
                    habitat_bay=rec.habitat_bay,
                    bell_id=rec.bell_id,
                    crew_id=rec.crew_id,
                    z_depth=z_d,
                    z_ppo2=z_o,
                    z_run_hours=z_r,
                    z_deco_hours=z_c,
                    cns_confidence_weight=conf,
                    composite_suitability=suitability,
                    raw_slot_score=rec.chamber_slot_score,
                )
            )
        return tuple(features)
