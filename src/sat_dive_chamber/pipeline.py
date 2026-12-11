"""End-to-end chamber assignment micro-batch orchestration and rollback coordinator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from sat_dive_chamber.chamber_wal_vault import (
    ChamberWalVaultService,
    RollbackResult,
    VersionConflictError,
    VersionSnapshot,
)
from sat_dive_chamber.deco_rank_accum import (
    AccumPolicy,
    DecoRankAccumService,
    RankingModelState,
)
from sat_dive_chamber.dive_equiv_bench import DiveEquivBenchService
from sat_dive_chamber.diver_bell_intake import (
    BellIntakeService,
    BellRunRecord,
    IntakeWindowPolicy,
)
from sat_dive_chamber.habitat_bay_reduce import (
    HabitatBayReduceService,
    ReducedChamberRanking,
    ScoredCandidate,
)
from sat_dive_chamber.heliox_depth_norm import (
    HelioxDepthNormService,
    NormalizationPolicy,
)
from sat_dive_chamber.oxygen_tox_guard import (
    OxygenToxGuardService,
    ToxGuardPolicy,
)


@dataclass(frozen=True)
class PipelineCommitReport:
    """Structured output returned after committing one bell-run shift batch."""

    snapshot: VersionSnapshot
    excluded_total: int
    excluded_future_ts: int
    excluded_padding_or_lock: int
    stale_rejected_count: int
    quarantined_bays: tuple[str, ...]
    attenuated_bays: tuple[str, ...]
    clipped_grad_norm: float
    decayed_lr: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize commit report to JSON-compatible dictionary."""
        return {
            "version_id": self.snapshot.version_id,
            "table_version": self.snapshot.table_version,
            "step_index": self.snapshot.step_index,
            "idempotency_key": self.snapshot.idempotency_key,
            "dive_shift_id": self.snapshot.dive_shift_id,
            "active_count": self.snapshot.active_count,
            "global_mean_score": self.snapshot.global_mean_score,
            "dyadic_digest": self.snapshot.dyadic_digest,
            "ranked_bays": list(self.snapshot.ranked_bays),
            "weights": list(self.snapshot.weights),
            "status": self.snapshot.status,
            "idempotent_replay": self.snapshot.idempotent_replay,
            "excluded_total": self.excluded_total,
            "excluded_future_ts": self.excluded_future_ts,
            "excluded_padding_or_lock": self.excluded_padding_or_lock,
            "stale_rejected_count": self.stale_rejected_count,
            "quarantined_bays": list(self.quarantined_bays),
            "attenuated_bays": list(self.attenuated_bays),
            "clipped_grad_norm": round(self.clipped_grad_norm, 6),
            "decayed_lr": round(self.decayed_lr, 6),
        }


class ChamberAssignmentPipeline:
    """Coordinate intake, normalization, gating, reduction, accumulation, and WAL vault."""

    def __init__(
        self,
        db_path: str = ":memory:",
        table_version: int = 3,
        micro_batch_size: int = 4,
    ) -> None:
        self._table_version = table_version
        self._intake = BellIntakeService(default_micro_batch_size=micro_batch_size)
        self._norm = HelioxDepthNormService(NormalizationPolicy())
        self._tox_guard = OxygenToxGuardService(ToxGuardPolicy(active_table_version=table_version))
        self._reducer = HabitatBayReduceService()
        self._accum = DecoRankAccumService(AccumPolicy(), initial_table_version=table_version)
        self._vault = ChamberWalVaultService(db_path=db_path)
        self._bench = DiveEquivBenchService()
        self._shift_candidates: dict[str, tuple[ScoredCandidate, ...]] = {}
        self._latest_ranking: ReducedChamberRanking = self._reducer.reduce_candidates(())

    @property
    def table_version(self) -> int:
        """Return currently fenced diving-table version."""
        return self._table_version

    @property
    def vault(self) -> ChamberWalVaultService:
        """Return WAL checkpoint vault service."""
        return self._vault

    @property
    def accumulator_state(self) -> RankingModelState:
        """Return current ranking accumulator state."""
        return self._accum.state

    @property
    def latest_ranking(self) -> ReducedChamberRanking:
        """Return most recent reduced chamber ranking."""
        return self._latest_ranking

    def close(self) -> None:
        """Release SQLite vault resources."""
        self._vault.close()

    def set_table_version(self, new_table_version: int) -> None:
        """Advance active diving-table version across guard and accumulator."""
        self._table_version = new_table_version
        self._tox_guard = self._tox_guard.with_table_version(new_table_version)
        if new_table_version > self._accum.state.table_version:
            self._accum.advance_table_version(new_table_version)

    def commit_shift_batch(
        self,
        records: Sequence[BellRunRecord],
        dive_shift_id: str,
        idempotency_key: str,
        cutoff_ts: int,
        expected_version: int | None = None,
        micro_batch_size: int | None = None,
    ) -> PipelineCommitReport:
        """Execute full batch-invariant ranking pipeline and commit atomically."""
        # Check idempotent replay before mutating accumulator state.
        for existing in self._vault.list_versions(include_rolled_back=True):
            if existing.idempotency_key == idempotency_key:
                replay = VersionSnapshot(
                    version_id=existing.version_id,
                    table_version=existing.table_version,
                    step_index=existing.step_index,
                    idempotency_key=existing.idempotency_key,
                    dive_shift_id=existing.dive_shift_id,
                    active_count=existing.active_count,
                    global_scaled_score=existing.global_scaled_score,
                    global_scaled_weight=existing.global_scaled_weight,
                    global_mean_score=existing.global_mean_score,
                    dyadic_digest=existing.dyadic_digest,
                    ranked_bays=existing.ranked_bays,
                    weights=existing.weights,
                    status=existing.status,
                    idempotent_replay=True,
                )
                return PipelineCommitReport(
                    snapshot=replay,
                    excluded_total=0,
                    excluded_future_ts=0,
                    excluded_padding_or_lock=0,
                    stale_rejected_count=0,
                    quarantined_bays=(),
                    attenuated_bays=(),
                    clipped_grad_norm=0.0,
                    decayed_lr=self._accum.state.last_decayed_lr,
                )

        # Screen causal window and maintenance/padding masks without filtering table version yet
        # so oxygen_tox_guard can audit stale table versions explicitly.
        intake_policy = IntakeWindowPolicy(cutoff_ts=cutoff_ts, expected_table_version=None)
        sliced = self._intake.screen_and_slice(records, intake_policy)

        tox_report = self._tox_guard.screen_records(
            sliced.active_records,
            active_table_version=self._table_version,
        )
        valid_records = tuple(
            rec for rec in sliced.active_records if rec.record_id() not in tox_report.stale_rejected_ids
        )

        stats = self._norm.compute_stats(valid_records, habitat_bay="ALL")
        chunks = self._intake.slice_micro_batches(valid_records, micro_batch_size)
        merged_ranking: ReducedChamberRanking | None = None
        all_candidates: list[ScoredCandidate] = []

        # Preserve prior accumulator snapshot in case WAL commit hits optimistic conflict.
        prior_accum_state = self._accum.state
        for chunk in chunks:
            feats = self._norm.transform_records(chunk, stats)
            cands = self._reducer.build_candidates(feats, tox_report)
            all_candidates.extend(cands)
            sub_rank = self._reducer.reduce_candidates(cands)
            self._accum.accumulate_micro_batch(sub_rank, table_version=self._table_version)
            merged_ranking = (
                sub_rank
                if merged_ranking is None
                else self._reducer.merge_rankings(merged_ranking, sub_rank)
            )

        final_ranking = (
            merged_ranking
            if merged_ranking is not None
            else self._reducer.reduce_candidates(())
        )
        step_res = self._accum.flush_step(expected_table_version=self._table_version)

        target_expected = (
            self._vault.current_version() if expected_version is None else expected_version
        )
        envelope = self._vault.build_envelope(
            idempotency_key=idempotency_key,
            dive_shift_id=dive_shift_id,
            expected_version=target_expected,
            table_version=self._table_version,
            step_index=self._accum.state.step_index,
            ranking=final_ranking,
            weights=self._accum.state.weights,
            tox_report=tox_report,
        )
        try:
            snapshot = self._vault.commit_shift(envelope)
        except VersionConflictError:
            self._accum.reset_for_rollback(
                restored_table_version=prior_accum_state.table_version,
                restored_weights=prior_accum_state.weights,
                restored_step_index=prior_accum_state.step_index,
            )
            raise

        self._shift_candidates[dive_shift_id] = tuple(all_candidates)
        self._latest_ranking = final_ranking
        return PipelineCommitReport(
            snapshot=snapshot,
            excluded_total=sliced.exclusions.total_excluded(),
            excluded_future_ts=sliced.exclusions.future_ts,
            excluded_padding_or_lock=(
                sliced.exclusions.padding_slot
                + sliced.exclusions.maintenance_lock
                + sliced.exclusions.sentinel_id
            ),
            stale_rejected_count=len(tox_report.stale_rejected_ids),
            quarantined_bays=tox_report.quarantined_bays,
            attenuated_bays=tox_report.attenuated_bays,
            clipped_grad_norm=step_res.clipped_grad_norm,
            decayed_lr=step_res.decayed_lr,
        )

    def rollback_to_version(self, target_version: int) -> RollbackResult:
        """Roll back WAL vault and isolate downstream reducer and accumulator state."""
        res = self._vault.rollback_to_version(target_version)
        self._table_version = res.restored_table_version
        self._tox_guard = self._tox_guard.with_table_version(res.restored_table_version)
        self._accum.reset_for_rollback(
            restored_table_version=res.restored_table_version,
            restored_weights=res.restored_weights,
            restored_step_index=res.restored_step_index,
        )
        self._latest_ranking = self._reducer.reduce_candidates(())
        return res

    def retract_late_shift(self, dive_shift_id: str) -> dict[str, Any]:
        """Retract a late-invalidated shift across reducer, accumulator, and WAL vault."""
        retracted_cands = self._shift_candidates.pop(dive_shift_id, ())
        post_retract_ranking = self._reducer.retract_candidates(
            self._latest_ranking,
            retracted_cands,
        )
        rb = self._vault.retract_shift(dive_shift_id)
        self._table_version = rb.restored_table_version
        self._tox_guard = self._tox_guard.with_table_version(rb.restored_table_version)
        self._accum.reset_for_rollback(
            restored_table_version=rb.restored_table_version,
            restored_weights=rb.restored_weights,
            restored_step_index=rb.restored_step_index,
        )
        self._latest_ranking = post_retract_ranking
        return {
            "retracted_shift_id": dive_shift_id,
            "previous_version": rb.previous_version,
            "restored_version": rb.restored_version,
            "restored_table_version": rb.restored_table_version,
            "restored_weights": list(rb.restored_weights),
            "post_retract_active_count": post_retract_ranking.total_active_count,
            "post_retract_digest": post_retract_ranking.dyadic_digest,
            "purged_commits": list(rb.purged_commits),
            "released_holds": rb.released_holds,
        }

    def load_sample_records(self, sample_dir: Path | None = None) -> tuple[list[BellRunRecord], int, int]:
        """Load starboard and port saturation bay JSON fixtures."""
        base = sample_dir or (Path(__file__).resolve().parents[2] / "sample_data")
        records: list[BellRunRecord] = []
        cutoff_ts = 1733745600
        table_ver = self._table_version
        for fname in ("dsv_bay_starboard.json", "dsv_bay_port.json"):
            fpath = base / fname
            if fpath.exists():
                payload = json.loads(fpath.read_text(encoding="utf-8"))
                cutoff_ts = int(payload.get("cutoff_ts", cutoff_ts))
                table_ver = int(payload.get("table_version", table_ver))
                for item in payload.get("records", []):
                    records.append(BellRunRecord.from_dict(item))
        if not records:
            records = list(self._bench.generate_synthetic_workload(12, cutoff_ts, table_ver))
        return records, cutoff_ts, table_ver

    def run_fault_replay(self) -> dict[str, Any]:
        """Run full 6-mode parity check plus stale-version, conflict, and late-retraction faults."""
        parity_report = self._bench.run_parity_suite(bench_batches=2)
        records = list(self._bench.generate_synthetic_workload(16, 1733745600, 3, seed=77))
        shift_a = records[:8]
        shift_b = records[8:]

        # Commit shift A, then commit shift B, then inject stale table version & conflict.
        commit_a = self.commit_shift_batch(
            shift_a,
            dive_shift_id="FAULT-SHIFT-A",
            idempotency_key="fault-key-a",
            cutoff_ts=1733745600,
            expected_version=0,
        )
        commit_b = self.commit_shift_batch(
            shift_b,
            dive_shift_id="FAULT-SHIFT-B",
            idempotency_key="fault-key-b",
            cutoff_ts=1733745600,
            expected_version=commit_a.snapshot.version_id,
        )

        # Inject a stale diving-table version record and confirm rejection.
        stale_rec = BellRunRecord(
            dive_shift_id="FAULT-STALE",
            bell_id="BELL-STALE-01",
            habitat_bay="BAY-STBD-A",
            crew_id="DIV-STALE",
            event_ts=1733742500,
            storage_depth_bar=19.0,
            ppo2_bar=0.45,
            bell_run_hours=5.0,
            cum_deco_hours=15.0,
            cns_load_pct=25.0,
            co2_scrub_ppm=350.0,
            chamber_slot_score=0.80,
            table_version=1,
        )
        tox_stale = self._tox_guard.screen_records((stale_rec,), active_table_version=3)

        # Inject optimistic version conflict.
        conflict_caught = False
        try:
            self.commit_shift_batch(
                shift_a,
                dive_shift_id="FAULT-CONFLICT",
                idempotency_key="fault-key-conflict",
                cutoff_ts=1733745600,
                expected_version=0,
            )
        except VersionConflictError:
            conflict_caught = True

        # Retract shift B and verify vault + accumulator return cleanly to commit A.
        retract_out = self.retract_late_shift("FAULT-SHIFT-B")
        head_after = self._vault.get_snapshot()
        retract_restored_ok = (
            head_after is not None
            and head_after.version_id == commit_a.snapshot.version_id
            and self._accum.state.weights == commit_a.snapshot.weights
            and self._accum.state.pending_sample_count == 0
        )

        return {
            "parity": parity_report.to_dict(),
            "fault_scenarios": {
                "stale_table_rejected_count": len(tox_stale.stale_rejected_ids),
                "optimistic_conflict_caught": conflict_caught,
                "commit_b_version": commit_b.snapshot.version_id,
                "late_retraction": retract_out,
                "accumulator_isolated_after_retract": retract_restored_ok,
            },
            "all_faults_passed": (
                parity_report.all_parity_passed
                and len(tox_stale.stale_rejected_ids) == 1
                and conflict_caught
                and retract_restored_ok
            ),
        }
