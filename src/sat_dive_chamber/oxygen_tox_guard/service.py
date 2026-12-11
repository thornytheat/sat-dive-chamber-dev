"""Physiological risk normalization, bay attenuation, and stale table rejection."""

from __future__ import annotations

import math
from typing import Sequence

from sat_dive_chamber.diver_bell_intake.contracts import BellRunRecord
from sat_dive_chamber.oxygen_tox_guard.contracts import (
    BayRiskAssessment,
    ToxGuardPolicy,
    ToxScreenReport,
)


class OxygenToxGuardService:
    """Screen habitat bays for hyperoxia, CO2 breakthrough, and stale tables."""

    def __init__(self, policy: ToxGuardPolicy | None = None) -> None:
        self._policy = policy or ToxGuardPolicy()

    @property
    def policy(self) -> ToxGuardPolicy:
        """Return active toxicity guard policy."""
        return self._policy

    def with_table_version(self, table_version: int) -> "OxygenToxGuardService":
        """Create a new guard bound to a different active diving-table version."""
        p = self._policy
        updated = ToxGuardPolicy(
            active_table_version=table_version,
            max_ppo2_bar=p.max_ppo2_bar,
            quarantine_ppo2_bar=p.quarantine_ppo2_bar,
            max_co2_ppm=p.max_co2_ppm,
            quarantine_co2_ppm=p.quarantine_co2_ppm,
            max_cns_pct=p.max_cns_pct,
            quarantine_cns_pct=p.quarantine_cns_pct,
            attenuation_floor=p.attenuation_floor,
        )
        return OxygenToxGuardService(updated)

    def safe_log_domain_risk(
        self,
        ppo2_bar: float,
        co2_ppm: float,
        cns_pct: float,
    ) -> float:
        """Normalize extreme physiological telemetry into [0.0, 1.0] without overflow."""
        p = self._policy
        ppo2_scale = max(p.quarantine_ppo2_bar - p.max_ppo2_bar, 1e-6)
        co2_scale = max(p.quarantine_co2_ppm - p.max_co2_ppm, 1e-6)
        cns_scale = max(p.quarantine_cns_pct - p.max_cns_pct, 1e-6)

        # Signed excess ratios can reach +/- 1e6 under faulty sensors; stabilize in log domain.
        r_ppo2 = (float(ppo2_bar) - p.max_ppo2_bar) / ppo2_scale
        r_co2 = (float(co2_ppm) - p.max_co2_ppm) / co2_scale
        r_cns = (float(cns_pct) - p.max_cns_pct) / cns_scale

        logits = (r_ppo2 * 2.5, r_co2 * 2.0, r_cns * 1.8)
        peak = max(logits)
        # Smooth maximum via max-shifted exponential sum in log space.
        shifted_sum = sum(math.exp(max(val - peak, -700.0)) for val in logits)
        smooth_max = peak + math.log(shifted_sum) - math.log(float(len(logits)))

        if smooth_max >= 0.0:
            exp_neg = math.exp(-min(smooth_max, 700.0))
            return 1.0 / (1.0 + exp_neg)
        exp_pos = math.exp(max(smooth_max, -700.0))
        return exp_pos / (1.0 + exp_pos)

    def _classify_bay(
        self,
        habitat_bay: str,
        count: int,
        max_ppo2: float,
        max_co2: float,
        max_cns: float,
    ) -> BayRiskAssessment:
        """Assign OK, ATTENUATED, or QUARANTINED gate factor from bay peak readings."""
        p = self._policy
        risk = self.safe_log_domain_risk(max_ppo2, max_co2, max_cns)

        quarantine_reasons: list[str] = []
        if max_ppo2 >= p.quarantine_ppo2_bar:
            quarantine_reasons.append(f"ppo2={max_ppo2:.3f}>={p.quarantine_ppo2_bar}")
        if max_co2 >= p.quarantine_co2_ppm:
            quarantine_reasons.append(f"co2={max_co2:.1f}>={p.quarantine_co2_ppm}")
        if max_cns >= p.quarantine_cns_pct:
            quarantine_reasons.append(f"cns={max_cns:.1f}>={p.quarantine_cns_pct}")

        if quarantine_reasons:
            return BayRiskAssessment(
                habitat_bay=habitat_bay,
                record_count=count,
                max_ppo2_bar=max_ppo2,
                max_co2_ppm=max_co2,
                max_cns_pct=max_cns,
                normalized_risk=risk,
                attenuation_factor=0.0,
                status="QUARANTINED",
                reason="; ".join(quarantine_reasons),
            )

        warn_reasons: list[str] = []
        if max_ppo2 > p.max_ppo2_bar:
            warn_reasons.append(f"ppo2={max_ppo2:.3f}>{p.max_ppo2_bar}")
        if max_co2 > p.max_co2_ppm:
            warn_reasons.append(f"co2={max_co2:.1f}>{p.max_co2_ppm}")
        if max_cns > p.max_cns_pct:
            warn_reasons.append(f"cns={max_cns:.1f}>{p.max_cns_pct}")

        if warn_reasons:
            attenuated = max(p.attenuation_floor, 1.0 - (0.75 * risk))
            return BayRiskAssessment(
                habitat_bay=habitat_bay,
                record_count=count,
                max_ppo2_bar=max_ppo2,
                max_co2_ppm=max_co2,
                max_cns_pct=max_cns,
                normalized_risk=risk,
                attenuation_factor=round(attenuated, 12),
                status="ATTENUATED",
                reason="; ".join(warn_reasons),
            )

        return BayRiskAssessment(
            habitat_bay=habitat_bay,
            record_count=count,
            max_ppo2_bar=max_ppo2,
            max_co2_ppm=max_co2,
            max_cns_pct=max_cns,
            normalized_risk=risk,
            attenuation_factor=1.0,
            status="OK",
            reason="nominal_heliox_envelope",
        )

    def screen_records(
        self,
        records: Sequence[BellRunRecord],
        active_table_version: int | None = None,
    ) -> ToxScreenReport:
        """Evaluate physiological risk per bay and reject stale table versions."""
        expected_ver = (
            self._policy.active_table_version
            if active_table_version is None
            else active_table_version
        )
        stale_ids: list[str] = []
        by_bay: dict[str, list[BellRunRecord]] = {}

        for rec in sorted(records, key=lambda item: item.canonical_key()):
            if rec.table_version != expected_ver:
                stale_ids.append(rec.record_id())
                continue
            by_bay.setdefault(rec.habitat_bay, []).append(rec)

        assessments: dict[str, BayRiskAssessment] = {}
        quarantined: list[str] = []
        attenuated: list[str] = []
        record_weights: dict[str, float] = {}

        for bay in sorted(by_bay):
            bay_recs = by_bay[bay]
            assessment = self._classify_bay(
                habitat_bay=bay,
                count=len(bay_recs),
                max_ppo2=max(r.ppo2_bar for r in bay_recs),
                max_co2=max(r.co2_scrub_ppm for r in bay_recs),
                max_cns=max(r.cns_load_pct for r in bay_recs),
            )
            assessments[bay] = assessment
            if assessment.status == "QUARANTINED":
                quarantined.append(bay)
            elif assessment.status == "ATTENUATED":
                attenuated.append(bay)
            for rec in bay_recs:
                record_weights[rec.record_id()] = assessment.attenuation_factor

        return ToxScreenReport(
            active_table_version=expected_ver,
            assessments=assessments,
            quarantined_bays=tuple(quarantined),
            attenuated_bays=tuple(attenuated),
            stale_rejected_ids=tuple(stale_ids),
            record_weights=record_weights,
        )

    def merge_reports(
        self,
        left: ToxScreenReport,
        right: ToxScreenReport,
    ) -> ToxScreenReport:
        """Associatively combine two shard toxicity reports by bay peak maxima."""
        if left.active_table_version != right.active_table_version:
            raise ValueError("Cannot merge ToxScreenReports from different table versions")
        all_bays = sorted(set(left.assessments) | set(right.assessments))
        merged_assessments: dict[str, BayRiskAssessment] = {}
        quarantined: list[str] = []
        attenuated: list[str] = []

        for bay in all_bays:
            a = left.assessments.get(bay)
            b = right.assessments.get(bay)
            if a is None and b is not None:
                res = b
            elif b is None and a is not None:
                res = a
            else:
                assert a is not None and b is not None
                res = self._classify_bay(
                    habitat_bay=bay,
                    count=a.record_count + b.record_count,
                    max_ppo2=max(a.max_ppo2_bar, b.max_ppo2_bar),
                    max_co2=max(a.max_co2_ppm, b.max_co2_ppm),
                    max_cns=max(a.max_cns_pct, b.max_cns_pct),
                )
            merged_assessments[bay] = res
            if res.status == "QUARANTINED":
                quarantined.append(bay)
            elif res.status == "ATTENUATED":
                attenuated.append(bay)

        merged_weights: dict[str, float] = {}
        for rec_id in sorted(set(left.record_weights) | set(right.record_weights)):
            bay_prefix = rec_id.split("|", 1)[0]
            merged_weights[rec_id] = merged_assessments[bay_prefix].attenuation_factor

        stale_union = tuple(sorted(set(left.stale_rejected_ids) | set(right.stale_rejected_ids)))
        return ToxScreenReport(
            active_table_version=left.active_table_version,
            assessments=merged_assessments,
            quarantined_bays=tuple(quarantined),
            attenuated_bays=tuple(attenuated),
            stale_rejected_ids=stale_union,
            record_weights=merged_weights,
        )
