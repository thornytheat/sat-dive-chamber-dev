"""Unit tests for oxygen_tox_guard outlier attenuation, quarantine, and table fencing."""

from __future__ import annotations

import math
import unittest

from sat_dive_chamber.diver_bell_intake import BellRunRecord
from sat_dive_chamber.oxygen_tox_guard import OxygenToxGuardService, ToxGuardPolicy


def _rec(
    crew_id: str,
    bay: str = "BAY-STBD-A",
    ppo2: float = 0.44,
    co2: float = 350.0,
    cns: float = 30.0,
    table_ver: int = 3,
) -> BellRunRecord:
    return BellRunRecord(
        dive_shift_id="SH-T",
        bell_id="BELL-T1",
        habitat_bay=bay,
        crew_id=crew_id,
        event_ts=1000,
        storage_depth_bar=20.0,
        ppo2_bar=ppo2,
        bell_run_hours=5.0,
        cum_deco_hours=16.0,
        cns_load_pct=cns,
        co2_scrub_ppm=co2,
        chamber_slot_score=0.85,
        table_version=table_ver,
    )


class TestOxygenToxGuard(unittest.TestCase):
    """Verify hyperoxic/CO2 gating, log-domain risk normalization, and version fencing."""

    def setUp(self) -> None:
        self.svc = OxygenToxGuardService(ToxGuardPolicy(active_table_version=3))

    def test_nominal_bay_receives_unit_weight(self) -> None:
        report = self.svc.screen_records([_rec("DIV-1"), _rec("DIV-2")])
        self.assertEqual(report.assessments["BAY-STBD-A"].status, "OK")
        self.assertEqual(report.bay_weight("BAY-STBD-A"), 1.0)
        self.assertEqual(report.quarantined_bays, ())

    def test_mild_hyperoxic_or_co2_bay_is_attenuated(self) -> None:
        recs = [
            _rec("DIV-1", bay="BAY-PORT-A", ppo2=0.45, co2=360.0),
            _rec("DIV-2", bay="BAY-PORT-B", ppo2=0.70, co2=1100.0, cns=75.0),
        ]
        report = self.svc.screen_records(recs)
        self.assertEqual(report.assessments["BAY-PORT-B"].status, "ATTENUATED")
        self.assertIn("BAY-PORT-B", report.attenuated_bays)
        w = report.bay_weight("BAY-PORT-B")
        self.assertGreater(w, 0.0)
        self.assertLess(w, 1.0)

    def test_severe_scrubber_or_hyperoxic_bay_is_quarantined(self) -> None:
        recs = [
            _rec("DIV-1", bay="BAY-SAFE", ppo2=0.44, co2=350.0, cns=25.0),
            _rec("DIV-2", bay="BAY-TOX", ppo2=0.92, co2=1700.0, cns=98.0),
        ]
        report = self.svc.screen_records(recs)
        self.assertEqual(report.assessments["BAY-TOX"].status, "QUARANTINED")
        self.assertEqual(report.bay_weight("BAY-TOX"), 0.0)
        self.assertEqual(report.quarantined_bays, ("BAY-TOX",))

    def test_extreme_physiological_values_no_overflow_or_nan(self) -> None:
        extremes = [
            (1e5, 1e6, 1e5),
            (-1e5, -1e6, -1e5),
            (1e5, -1e6, 0.0),
            (0.0, 0.0, 0.0),
        ]
        for ppo2, co2, cns in extremes:
            risk = self.svc.safe_log_domain_risk(ppo2, co2, cns)
            self.assertTrue(math.isfinite(risk))
            self.assertGreaterEqual(risk, 0.0)
            self.assertLessEqual(risk, 1.0)

    def test_stale_diving_table_version_rejected(self) -> None:
        recs = [
            _rec("DIV-VALID", table_ver=3),
            _rec("DIV-STALE", table_ver=2),
            _rec("DIV-FUTURE", table_ver=4),
        ]
        report = self.svc.screen_records(recs)
        self.assertEqual(len(report.stale_rejected_ids), 2)
        self.assertEqual(len(report.record_weights), 1)

    def test_merge_reports_matches_full_screening(self) -> None:
        recs = [
            _rec("DIV-1", bay="BAY-A", ppo2=0.44, co2=350.0),
            _rec("DIV-2", bay="BAY-A", ppo2=0.68, co2=1050.0),
            _rec("DIV-3", bay="BAY-B", ppo2=0.95, co2=1800.0),
        ]
        full = self.svc.screen_records(recs)
        shard_1 = self.svc.screen_records(recs[:1])
        shard_2 = self.svc.screen_records(recs[1:])
        merged = self.svc.merge_reports(shard_2, shard_1)
        self.assertEqual(full.quarantined_bays, merged.quarantined_bays)
        self.assertEqual(full.attenuated_bays, merged.attenuated_bays)
        self.assertEqual(full.record_weights, merged.record_weights)


if __name__ == "__main__":
    unittest.main()
