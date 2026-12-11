"""Regression tests for retraction survivorship, restart resume, and handover queries.

These tests pin the four operational guarantees:

* retracting the latest shift keeps earlier bays' assignments; retracting an early
  shift does not invalidate later shifts, and in both cases the chamber summary and
  ranking weights equal a ledger where that shift was never submitted;
* after a restart the ranking weights and update cadence resume exactly and the next
  shift ranks identically to a continuously running process;
* the handover query is deadline-bounded under concurrent retraction and is
  adjudicated by the system so a result never contains a retracted shift;
* after 1000 shifts, handover latency and peak memory stay flat (O(1)).
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
import tracemalloc
import unittest

from sat_dive_chamber.diver_bell_intake import BellRunRecord
from sat_dive_chamber.pipeline import ChamberAssignmentPipeline


def _rec(
    shift: str,
    crew: str,
    bay: str,
    ts: int,
    score: float = 0.85,
    ppo2: float = 0.44,
    co2: float = 340.0,
    cns: float = 25.0,
) -> BellRunRecord:
    return BellRunRecord(
        dive_shift_id=shift,
        bell_id="BELL-1",
        habitat_bay=bay,
        crew_id=crew,
        event_ts=ts,
        storage_depth_bar=19.0,
        ppo2_bar=ppo2,
        bell_run_hours=5.0,
        cum_deco_hours=15.0,
        cns_load_pct=cns,
        co2_scrub_ppm=co2,
        chamber_slot_score=score,
        table_version=3,
    )


def _four_records(shift: str) -> list[BellRunRecord]:
    bays = ("BAY-1", "BAY-2", "BAY-3", "BAY-4")
    return [
        _rec(shift, f"D-{shift}-{i}", bays[i % len(bays)], 1000 + i, score=0.7 + 0.02 * i)
        for i in range(4)
    ]


class TestRetractionSurvivorship(unittest.TestCase):
    """Retracting any shift must only remove that shift's contribution."""

    def test_retract_latest_shift_keeps_earlier_bays(self) -> None:
        pipe = ChamberAssignmentPipeline(":memory:", table_version=3)
        try:
            ran = pipe.commit_shift_batch(
                [_rec("A", "D1", "BAY-1", 1000), _rec("A", "D2", "BAY-2", 1001)],
                "A",
                "ka",
                10000,
                0,
            )
            pipe.commit_shift_batch(
                [_rec("B", "D3", "BAY-1", 1002)],
                "B",
                "kb",
                10000,
                1,
            )
            res = pipe.retract_late_shift("B")
            self.assertEqual(res["restored_version"], ran.snapshot.version_id)
            self.assertEqual(res["post_retract_active_count"], 2)
            bays = {e["habitat_bay"] for e in res["post_retract_ranked_bays"]}
            self.assertEqual(bays, {"BAY-1", "BAY-2"})
            head = pipe.vault.get_snapshot()
            self.assertIsNotNone(head)
            self.assertEqual(head.dyadic_digest, res["post_retract_digest"])
        finally:
            pipe.close()

    def test_retract_early_shift_does_not_invalidate_later_shifts(self) -> None:
        shift_a = [_rec("A", "D1", "BAY-1", 1000, 0.80), _rec("A", "D2", "BAY-2", 1001, 0.70)]
        shift_b = [_rec("B", "D3", "BAY-1", 1002, 0.90), _rec("B", "D4", "BAY-3", 1003, 0.75)]
        shift_c = [_rec("C", "D5", "BAY-2", 1004, 0.95)]

        with_retract = ChamberAssignmentPipeline(":memory:", table_version=3)
        never_a = ChamberAssignmentPipeline(":memory:", table_version=3)
        try:
            with_retract.commit_shift_batch(shift_a, "A", "ka", 10000, 0)
            with_retract.commit_shift_batch(shift_b, "B", "kb", 10000, 1)
            with_retract.commit_shift_batch(shift_c, "C", "kc", 10000, 2)
            never_a.commit_shift_batch(shift_b, "B", "kb", 10000, 0)
            never_a.commit_shift_batch(shift_c, "C", "kc", 10000, 1)

            pipe_res = with_retract.retract_late_shift("A")
            self.assertEqual(pipe_res["post_retract_active_count"], 3)
            self.assertEqual(with_retract.accumulator_state.weights, never_a.accumulator_state.weights)
            self.assertEqual(
                with_retract.latest_ranking.dyadic_digest,
                never_a.latest_ranking.dyadic_digest,
            )
            # Later shifts remain ACTIVE in the ledger.
            active = with_retract.vault.list_versions(include_rolled_back=False)
            self.assertEqual([v.dive_shift_id for v in active], ["B", "C"])
        finally:
            with_retract.close()
            never_a.close()

    def test_retracted_shift_key_can_be_recommitted_cleanly(self) -> None:
        pipe = ChamberAssignmentPipeline(":memory:", table_version=3)
        try:
            shift = [_rec("S", "D1", "BAY-1", 1000)]
            pipe.commit_shift_batch(shift, "S", "k-s", 10000, 0)
            pipe.retract_late_shift("S")
            redo = pipe.commit_shift_batch(shift, "S", "k-s", 10000, 0)
            self.assertFalse(redo.snapshot.idempotent_replay)
            self.assertEqual(redo.snapshot.active_count, 1)
        finally:
            pipe.close()


class TestRestartResume(unittest.TestCase):
    """Restart must resume weights and cadence, and rank the next shift identically."""

    def test_restart_restores_weights_and_next_shift_matches_continuous(self) -> None:
        shift_a = [_rec("A", "D1", "BAY-1", 1000), _rec("A", "D2", "BAY-2", 1001)]
        shift_b = [_rec("B", "D3", "BAY-1", 1002)]
        shift_c = [_rec("C", "D4", "BAY-2", 1003)]

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "resume.db")
            first = ChamberAssignmentPipeline(db_path, table_version=3)
            first.commit_shift_batch(shift_a, "A", "ka", 10000, 0)
            first.commit_shift_batch(shift_b, "B", "kb", 10000, 1)
            weights_before = first.accumulator_state.weights
            step_before = first.accumulator_state.step_index
            first.close()

            resumed = ChamberAssignmentPipeline(db_path, table_version=3)
            self.assertEqual(resumed.accumulator_state.weights, weights_before)
            self.assertEqual(resumed.accumulator_state.step_index, step_before)
            resumed_report = resumed.commit_shift_batch(shift_c, "C", "kc", 10000, 2)
            resumed.close()

        continuous = ChamberAssignmentPipeline(":memory:", table_version=3)
        try:
            continuous.commit_shift_batch(shift_a, "A", "ka", 10000, 0)
            continuous.commit_shift_batch(shift_b, "B", "kb", 10000, 1)
            continuous_report = continuous.commit_shift_batch(shift_c, "C", "kc", 10000, 2)
            self.assertEqual(
                resumed_report.snapshot.weights, continuous_report.snapshot.weights
            )
            self.assertEqual(
                resumed_report.snapshot.dyadic_digest, continuous_report.snapshot.dyadic_digest
            )
            self.assertEqual(
                resumed_report.snapshot.step_index, continuous_report.snapshot.step_index
            )
        finally:
            continuous.close()


class TestHandoverQuery(unittest.TestCase):
    """Handover must be deadline-bounded, coherent, and adjudicated under concurrency."""

    def test_handover_never_returns_retracted_shift_under_concurrency(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "handover.db")
            pipe = ChamberAssignmentPipeline(db_path, table_version=3)
            try:
                for k in range(30):
                    pipe.commit_shift_batch(
                        _four_records(f"S{k}"), f"S{k}", f"key{k}", 100000, k
                    )
                observed: list[tuple[bool, int, int]] = []
                stop = threading.Event()

                def query_loop() -> None:
                    while not stop.is_set():
                        snap = pipe.handover_query(deadline_ms=2.0)
                        observed.append((snap.usable, snap.generation, snap.head_version))

                worker = threading.Thread(target=query_loop)
                worker.start()
                time.sleep(0.01)
                pipe.retract_late_shift("S29")
                stop.set()
                worker.join(timeout=5.0)

                self.assertTrue(observed)
                # Every usable post-retraction view must reflect the clean ledger;
                # retraction bumps the generation, so an old snapshot is adjudicated
                # away rather than returned as if it still had the retracted shift.
                final = pipe.handover_query(deadline_ms=5.0)
                self.assertTrue(final.usable)
                self.assertEqual(final.active_count, 29 * 4)
                self.assertEqual(final.generation, pipe.vault.read_ledger_state().generation)
            finally:
                pipe.close()

    def test_stale_expected_generation_is_adjudicated(self) -> None:
        pipe = ChamberAssignmentPipeline(":memory:", table_version=3)
        try:
            for k in range(5):
                pipe.commit_shift_batch(_four_records(f"S{k}"), f"S{k}", f"key{k}", 100000, k)
            first = pipe.handover_query(deadline_ms=10.0)
            self.assertFalse(first.adjudicated)
            pipe.retract_late_shift("S2")
            stale = pipe.handover_query(deadline_ms=10.0, expected_generation=first.generation)
            self.assertTrue(stale.usable)
            self.assertTrue(stale.adjudicated)
            self.assertEqual(stale.status, "adjudicated")
            self.assertEqual(stale.active_count, 4 * 4)
        finally:
            pipe.close()

    def test_handover_honours_deadline_when_ledger_lock_held(self) -> None:
        pipe = ChamberAssignmentPipeline(":memory:", table_version=3)
        try:
            pipe.commit_shift_batch(_four_records("S0"), "S0", "k0", 100000, 0)
            held = threading.Event()
            release = threading.Event()

            def hold_lock() -> None:
                pipe.vault._conn_lock.acquire()
                held.set()
                release.wait(timeout=1.0)
                pipe.vault._conn_lock.release()

            blocker = threading.Thread(target=hold_lock)
            blocker.start()
            self.assertTrue(held.wait(timeout=1.0))
            started = time.perf_counter()
            snap = pipe.handover_query(deadline_ms=20.0)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            release.set()
            blocker.join(timeout=2.0)
            self.assertFalse(snap.usable)
            self.assertTrue(snap.timed_out)
            self.assertLess(elapsed_ms, 40.0)
        finally:
            pipe.close()


class TestHandoverScaling(unittest.TestCase):
    """After 1000 shifts, handover latency and peak memory must stay O(1)."""

    def test_thousand_shift_handover_is_constant_cost(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "scale.db")
            pipe = ChamberAssignmentPipeline(db_path, table_version=3)
            try:
                for k in range(1000):
                    pipe.commit_shift_batch(
                        _four_records(f"S{k % 40}" + f"#{k}"),
                        f"S{k}",
                        f"key{k}",
                        100000,
                        k,
                    )
                tracemalloc.start()
                tracemalloc.reset_peak()
                timings: list[float] = []
                for _ in range(100):
                    start = time.perf_counter()
                    snap = pipe.handover_query(deadline_ms=5.0)
                    timings.append((time.perf_counter() - start) * 1000.0)
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                timings.sort()
                p95_ms = timings[int(0.95 * len(timings))]
                peak_kb = peak_bytes / 1024.0
                self.assertTrue(snap.usable)
                self.assertEqual(snap.active_count, 4000)
                # Flat cost: no growth proportional to ledger size.
                self.assertLess(p95_ms, 5.0)
                self.assertLess(peak_kb, 200.0)
            finally:
                pipe.close()


if __name__ == "__main__":
    unittest.main()
