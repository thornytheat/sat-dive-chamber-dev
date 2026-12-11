"""Unit tests for chamber_wal_vault SQLite WAL concurrency, idempotency, and rollback."""

from __future__ import annotations

import os
import tempfile
import unittest

from sat_dive_chamber.chamber_wal_vault import (
    ChamberWalVaultService,
    CommitEnvelope,
    VersionConflictError,
)
from sat_dive_chamber.diver_bell_intake import BellRunRecord
from sat_dive_chamber.pipeline import ChamberAssignmentPipeline


def _envelope(
    key: str,
    shift_id: str,
    expected_version: int,
    table_version: int = 3,
    digest: str = "abc123",
    holds: tuple[dict[str, object], ...] = (),
) -> CommitEnvelope:
    return CommitEnvelope(
        idempotency_key=key,
        dive_shift_id=shift_id,
        expected_version=expected_version,
        table_version=table_version,
        step_index=expected_version + 1,
        active_count=4,
        global_scaled_score=3_200_000_000_000,
        global_scaled_weight=4_000_000_000_000,
        global_mean_score=0.80,
        dyadic_digest=digest,
        ranked_bays=({"rank": 1, "habitat_bay": "BAY-STBD-A", "active_count": 4, "mean_score": 0.80},),
        weights=(0.29, 0.25, 0.21, 0.25),
        tox_holds=holds,
    )


def _sample_rec(crew: str, shift: str, bay: str = "BAY-STBD-A", ppo2: float = 0.44) -> BellRunRecord:
    return BellRunRecord(
        dive_shift_id=shift,
        bell_id="BELL-01",
        habitat_bay=bay,
        crew_id=crew,
        event_ts=1733742100,
        storage_depth_bar=19.2,
        ppo2_bar=ppo2,
        bell_run_hours=5.0,
        cum_deco_hours=15.0,
        cns_load_pct=25.0,
        co2_scrub_ppm=340.0,
        chamber_slot_score=0.85,
        table_version=3,
    )


class TestChamberWalVault(unittest.TestCase):
    """Verify WAL persistence, BEGIN IMMEDIATE conflicts, idempotency, and rollback."""

    def test_file_backed_wal_mode_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "chamber_wal.db")
            vault = ChamberWalVaultService(db_path=db_path)
            try:
                snap = vault.commit_shift(_envelope("k1", "SH-1", expected_version=0))
                self.assertEqual(snap.version_id, 1)
            finally:
                vault.close()

            reopened = ChamberWalVaultService(db_path=db_path)
            try:
                self.assertEqual(reopened.current_version(), 1)
                loaded = reopened.get_snapshot(1)
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertEqual(loaded.dive_shift_id, "SH-1")
            finally:
                reopened.close()

    def test_begin_immediate_optimistic_conflict_and_idempotency(self) -> None:
        vault = ChamberWalVaultService(":memory:")
        try:
            v1 = vault.commit_shift(_envelope("idem-1", "SH-1", expected_version=0))
            self.assertFalse(v1.idempotent_replay)

            # Same idempotency_key replays without advancing version or throwing conflict.
            replay = vault.commit_shift(_envelope("idem-1", "SH-1", expected_version=0))
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(replay.version_id, 1)
            self.assertEqual(vault.current_version(), 1)

            # Different key with stale expected_version raises VersionConflictError.
            with self.assertRaises(VersionConflictError):
                vault.commit_shift(_envelope("idem-2", "SH-2", expected_version=0))
            self.assertEqual(vault.current_version(), 1)
        finally:
            vault.close()

    def test_tox_holds_recorded_and_released_on_rollback(self) -> None:
        vault = ChamberWalVaultService(":memory:")
        try:
            vault.commit_shift(_envelope("k1", "SH-1", expected_version=0))
            hold = {
                "habitat_bay": "BAY-PORT-B",
                "status": "QUARANTINED",
                "risk_score": 0.99,
                "reason": "ppo2=0.92>=0.85",
            }
            vault.commit_shift(_envelope("k2", "SH-2", expected_version=1, holds=(hold,)))
            self.assertEqual(len(vault.list_tox_holds(active_only=True)), 1)

            rb = vault.rollback_to_version(1)
            self.assertEqual(rb.restored_version, 1)
            self.assertEqual(rb.released_holds, 1)
            self.assertEqual(len(vault.list_tox_holds(active_only=True)), 0)
        finally:
            vault.close()

    def test_retract_shift_rolls_back_to_prior_clean_version(self) -> None:
        vault = ChamberWalVaultService(":memory:")
        try:
            vault.commit_shift(_envelope("k1", "SH-A", expected_version=0, digest="dig-a"))
            vault.commit_shift(_envelope("k2", "SH-B", expected_version=1, digest="dig-b"))
            rb = vault.retract_shift("SH-B")
            self.assertEqual(rb.previous_version, 2)
            self.assertEqual(rb.restored_version, 1)
            self.assertEqual(rb.restored_digest, "dig-a")
            self.assertEqual(rb.purged_commits, ("k2",))
            self.assertEqual(vault.current_version(), 1)
        finally:
            vault.close()

    def test_rollback_to_zero_clears_active_head(self) -> None:
        vault = ChamberWalVaultService(":memory:")
        try:
            vault.commit_shift(_envelope("k1", "SH-A", expected_version=0))
            rb = vault.rollback_to_version(0)
            self.assertEqual(rb.restored_version, 0)
            self.assertEqual(vault.current_version(), 0)
            self.assertIsNone(vault.get_snapshot())
        finally:
            vault.close()

    def test_invalid_rollback_target_and_missing_shift_raise_value_error(self) -> None:
        vault = ChamberWalVaultService(":memory:")
        try:
            with self.assertRaises(ValueError):
                vault.rollback_to_version(5)
            with self.assertRaises(ValueError):
                vault.retract_shift("NO-SUCH-SHIFT")
        finally:
            vault.close()

    def test_rollback_and_retract_isolate_downstream_pipeline(self) -> None:
        pipe = ChamberAssignmentPipeline(db_path=":memory:", table_version=3)
        try:
            r1 = pipe.commit_shift_batch(
                [_sample_rec("DIV-1", "SH-A"), _sample_rec("DIV-2", "SH-A", bay="BAY-PORT-A")],
                dive_shift_id="SH-A",
                idempotency_key="pipe-a",
                cutoff_ts=1733745600,
                expected_version=0,
            )
            r2 = pipe.commit_shift_batch(
                [_sample_rec("DIV-3", "SH-B", bay="BAY-PORT-B", ppo2=0.91)],
                dive_shift_id="SH-B",
                idempotency_key="pipe-b",
                cutoff_ts=1733745600,
                expected_version=r1.snapshot.version_id,
            )
            self.assertEqual(r2.quarantined_bays, ("BAY-PORT-B",))

            retract_res = pipe.retract_late_shift("SH-B")
            self.assertEqual(retract_res["restored_version"], 1)
            self.assertEqual(pipe.vault.current_version(), 1)
            self.assertEqual(pipe.accumulator_state.weights, r1.snapshot.weights)
            self.assertEqual(pipe.accumulator_state.pending_sample_count, 0)
            self.assertEqual(len(pipe.vault.list_tox_holds(active_only=True)), 0)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
