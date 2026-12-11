"""Unit tests for diver_bell_intake causal cutoff, mask isolation, and slicing."""

from __future__ import annotations

import math
import unittest

from sat_dive_chamber.diver_bell_intake import (
    BellIntakeService,
    BellRunRecord,
    IntakeWindowPolicy,
)


def _make_record(
    crew_id: str = "DIV-01",
    habitat_bay: str = "BAY-STBD-A",
    event_ts: int = 1000,
    depth: float = 20.0,
    is_lock: bool = False,
    is_pad: bool = False,
    table_ver: int = 3,
) -> BellRunRecord:
    return BellRunRecord(
        dive_shift_id="SH-01",
        bell_id="BELL-01",
        habitat_bay=habitat_bay,
        crew_id=crew_id,
        event_ts=event_ts,
        storage_depth_bar=depth,
        ppo2_bar=0.44,
        bell_run_hours=5.0,
        cum_deco_hours=15.0,
        cns_load_pct=28.0,
        co2_scrub_ppm=340.0,
        chamber_slot_score=0.82,
        is_maintenance_lock=is_lock,
        is_padding=is_pad,
        table_version=table_ver,
    )


class TestDiverBellIntake(unittest.TestCase):
    """Verify causal windowing, mask isolation, and canonical bay ordering."""

    def setUp(self) -> None:
        self.svc = BellIntakeService(default_micro_batch_size=2)

    def test_causal_cutoff_rejects_future_bell_telemetry(self) -> None:
        recs = [
            _make_record("DIV-01", event_ts=990),
            _make_record("DIV-02", event_ts=1000),
            _make_record("DIV-03", event_ts=1001),
            _make_record("DIV-04", event_ts=1200),
        ]
        batch = self.svc.screen_and_slice(recs, IntakeWindowPolicy(cutoff_ts=1000))
        self.assertEqual([r.crew_id for r in batch.active_records], ["DIV-01", "DIV-02"])
        self.assertEqual(batch.exclusions.future_ts, 2)

    def test_padding_and_maintenance_lock_zero_contribution(self) -> None:
        base = [_make_record("DIV-01", event_ts=950), _make_record("DIV-02", event_ts=960)]
        mixed = self.svc.inject_padding_and_locks(
            base, cutoff_ts=1000, pad_count=3, lock_count=2, future_count=2
        )
        policy = IntakeWindowPolicy(cutoff_ts=1000)
        clean_res = self.svc.screen_and_slice(base, policy)
        mixed_res = self.svc.screen_and_slice(mixed, policy)
        self.assertEqual(clean_res.active_records, mixed_res.active_records)
        self.assertEqual(mixed_res.exclusions.padding_slot, 3)
        self.assertEqual(mixed_res.exclusions.maintenance_lock, 2)
        self.assertEqual(mixed_res.exclusions.future_ts, 2)

    def test_sentinel_and_non_finite_records_dropped(self) -> None:
        recs = [
            _make_record("PAD"),
            _make_record("LOCK"),
            _make_record("DIV-NAN", depth=math.nan),
            _make_record("DIV-INF", depth=math.inf),
            _make_record("DIV-OK", depth=18.5),
        ]
        batch = self.svc.screen_and_slice(recs, IntakeWindowPolicy(cutoff_ts=1000))
        self.assertEqual([r.crew_id for r in batch.active_records], ["DIV-OK"])
        self.assertEqual(batch.exclusions.sentinel_id, 2)
        self.assertEqual(batch.exclusions.non_finite, 2)

    def test_canonical_ordering_independent_of_arrival_order(self) -> None:
        recs = [
            _make_record("DIV-03", habitat_bay="BAY-PORT-B", event_ts=980),
            _make_record("DIV-01", habitat_bay="BAY-STBD-A", event_ts=970),
            _make_record("DIV-02", habitat_bay="BAY-PORT-A", event_ts=960),
        ]
        policy = IntakeWindowPolicy(cutoff_ts=1000)
        forward = self.svc.screen_and_slice(recs, policy)
        reverse = self.svc.screen_and_slice(list(reversed(recs)), policy)
        self.assertEqual(forward.active_records, reverse.active_records)
        self.assertEqual(list(forward.by_bay.keys()), ["BAY-PORT-A", "BAY-PORT-B", "BAY-STBD-A"])

    def test_duplicate_keys_and_stale_table_version_filtered(self) -> None:
        r1 = _make_record("DIV-01", event_ts=950, table_ver=3)
        r_dup = _make_record("DIV-01", event_ts=950, table_ver=3)
        r_stale = _make_record("DIV-02", event_ts=955, table_ver=2)
        policy = IntakeWindowPolicy(cutoff_ts=1000, expected_table_version=3)
        batch = self.svc.screen_and_slice([r1, r_dup, r_stale], policy)
        self.assertEqual(len(batch.active_records), 1)
        self.assertEqual(batch.exclusions.duplicate_key, 1)
        self.assertEqual(batch.exclusions.stale_version, 1)

    def test_micro_batch_slicing_preserves_total_records(self) -> None:
        recs = [_make_record(f"DIV-{i:02d}", event_ts=900 + i) for i in range(5)]
        chunks = self.svc.slice_micro_batches(recs, batch_size=2)
        self.assertEqual([len(c) for c in chunks], [2, 2, 1])
        flattened = [item for chunk in chunks for item in chunk]
        self.assertEqual(len(flattened), 5)


if __name__ == "__main__":
    unittest.main()
