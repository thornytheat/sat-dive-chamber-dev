"""Causal window filtering, slot isolation, and canonical bay slicing service."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from sat_dive_chamber.diver_bell_intake.contracts import (
    BaySliceBatch,
    BellRunRecord,
    IntakeExclusionCounts,
    IntakeWindowPolicy,
)


class BellIntakeService:
    """Screen saturation diving bell-run records and build canonical bay slices."""

    def __init__(self, default_micro_batch_size: int = 4) -> None:
        if default_micro_batch_size < 1:
            raise ValueError("default_micro_batch_size must be >= 1")
        self._default_micro_batch_size = default_micro_batch_size

    @property
    def default_micro_batch_size(self) -> int:
        """Return configured micro-batch chunk size."""
        return self._default_micro_batch_size

    def _all_numeric_finite(self, rec: BellRunRecord) -> bool:
        """Verify every numeric telemetry field is finite."""
        values = (
            rec.storage_depth_bar,
            rec.ppo2_bar,
            rec.bell_run_hours,
            rec.cum_deco_hours,
            rec.cns_load_pct,
            rec.co2_scrub_ppm,
            rec.chamber_slot_score,
        )
        return all(math.isfinite(val) for val in values)

    def _is_sentinel(self, rec: BellRunRecord, policy: IntakeWindowPolicy) -> bool:
        """Detect sentinel crew, bell, or bay markers that represent empty slots."""
        crew_norm = rec.crew_id.strip().upper()
        bell_norm = rec.bell_id.strip().upper()
        bay_norm = rec.habitat_bay.strip().upper()
        sentinels = {token.upper() for token in policy.sentinel_crew_ids}
        if crew_norm in sentinels:
            return True
        if not bell_norm or not bay_norm:
            return True
        if bell_norm in {"PAD", "LOCK"} or bay_norm in {"PAD", "LOCK"}:
            return True
        return False

    def screen_and_slice(
        self,
        records: Iterable[BellRunRecord],
        policy: IntakeWindowPolicy,
    ) -> BaySliceBatch:
        """Filter records under causal cutoff and return canonical bay slices."""
        future_ts = 0
        maintenance_lock = 0
        padding_slot = 0
        sentinel_id = 0
        non_finite = 0
        disallowed_bay = 0
        invalid_depth = 0
        stale_version = 0
        duplicate_key = 0

        allowed_set = set(policy.allowed_bays)
        accepted: list[BellRunRecord] = []
        seen_keys: set[tuple[str, str, str, str, int]] = set()

        for rec in records:
            if rec.is_padding:
                padding_slot += 1
                continue
            if rec.is_maintenance_lock:
                maintenance_lock += 1
                continue
            if self._is_sentinel(rec, policy):
                sentinel_id += 1
                continue
            if not self._all_numeric_finite(rec):
                non_finite += 1
                continue
            if rec.event_ts > policy.cutoff_ts:
                future_ts += 1
                continue
            if allowed_set and rec.habitat_bay not in allowed_set:
                disallowed_bay += 1
                continue
            if rec.storage_depth_bar < policy.min_storage_depth_bar:
                invalid_depth += 1
                continue
            if (
                policy.expected_table_version is not None
                and rec.table_version != policy.expected_table_version
            ):
                stale_version += 1
                continue

            key = rec.canonical_key()
            if key in seen_keys:
                duplicate_key += 1
                continue
            seen_keys.add(key)
            accepted.append(rec)

        ordered = tuple(sorted(accepted, key=lambda item: item.canonical_key()))
        grouped = self.partition_by_bay(ordered)
        exclusions = IntakeExclusionCounts(
            future_ts=future_ts,
            maintenance_lock=maintenance_lock,
            padding_slot=padding_slot,
            sentinel_id=sentinel_id,
            non_finite=non_finite,
            disallowed_bay=disallowed_bay,
            invalid_depth=invalid_depth,
            stale_version=stale_version,
            duplicate_key=duplicate_key,
        )
        return BaySliceBatch(
            cutoff_ts=policy.cutoff_ts,
            active_records=ordered,
            by_bay=grouped,
            exclusions=exclusions,
        )

    def partition_by_bay(
        self,
        records: Sequence[BellRunRecord],
    ) -> dict[str, tuple[BellRunRecord, ...]]:
        """Group canonically ordered records by habitat bay name."""
        buckets: dict[str, list[BellRunRecord]] = {}
        for rec in sorted(records, key=lambda item: item.canonical_key()):
            buckets.setdefault(rec.habitat_bay, []).append(rec)
        return {bay: tuple(buckets[bay]) for bay in sorted(buckets)}

    def slice_micro_batches(
        self,
        records: Sequence[BellRunRecord],
        batch_size: int | None = None,
    ) -> tuple[tuple[BellRunRecord, ...], ...]:
        """Partition ordered records into fixed-size deterministic micro-batches."""
        size = self._default_micro_batch_size if batch_size is None else batch_size
        if size < 1:
            raise ValueError("batch_size must be >= 1")
        if not records:
            return ()
        ordered = tuple(sorted(records, key=lambda item: item.canonical_key()))
        chunks: list[tuple[BellRunRecord, ...]] = []
        for start in range(0, len(ordered), size):
            chunks.append(ordered[start : start + size])
        return tuple(chunks)

    def inject_padding_and_locks(
        self,
        records: Sequence[BellRunRecord],
        cutoff_ts: int,
        pad_count: int = 2,
        lock_count: int = 2,
        future_count: int = 2,
    ) -> tuple[BellRunRecord, ...]:
        """Interleave benign active records with padding, locks, and future rows."""
        base_bay = records[0].habitat_bay if records else "BAY-STBD-A"
        base_ver = records[0].table_version if records else 1
        synthetic: list[BellRunRecord] = []

        for idx in range(pad_count):
            synthetic.append(
                BellRunRecord(
                    dive_shift_id="PAD-SHIFT",
                    bell_id=f"BELL-PAD-{idx}",
                    habitat_bay=base_bay,
                    crew_id="PAD",
                    event_ts=cutoff_ts - 10 - idx,
                    storage_depth_bar=999.0,
                    ppo2_bar=9.0,
                    bell_run_hours=99.0,
                    cum_deco_hours=99.0,
                    cns_load_pct=99.0,
                    co2_scrub_ppm=9999.0,
                    chamber_slot_score=9.9,
                    is_maintenance_lock=False,
                    is_padding=True,
                    table_version=base_ver,
                )
            )
        for idx in range(lock_count):
            synthetic.append(
                BellRunRecord(
                    dive_shift_id="LOCK-SHIFT",
                    bell_id=f"BELL-LOCK-{idx}",
                    habitat_bay=base_bay,
                    crew_id=f"LOCK-CREW-{idx}",
                    event_ts=cutoff_ts - 20 - idx,
                    storage_depth_bar=50.0,
                    ppo2_bar=0.5,
                    bell_run_hours=12.0,
                    cum_deco_hours=40.0,
                    cns_load_pct=40.0,
                    co2_scrub_ppm=500.0,
                    chamber_slot_score=0.95,
                    is_maintenance_lock=True,
                    is_padding=False,
                    table_version=base_ver,
                )
            )
        for idx in range(future_count):
            synthetic.append(
                BellRunRecord(
                    dive_shift_id="FUTURE-SHIFT",
                    bell_id=f"BELL-FUT-{idx}",
                    habitat_bay=base_bay,
                    crew_id=f"DIV-FUT-{idx}",
                    event_ts=cutoff_ts + 60 + idx,
                    storage_depth_bar=21.0,
                    ppo2_bar=0.45,
                    bell_run_hours=5.0,
                    cum_deco_hours=18.0,
                    cns_load_pct=25.0,
                    co2_scrub_ppm=320.0,
                    chamber_slot_score=0.98,
                    is_maintenance_lock=False,
                    is_padding=False,
                    table_version=base_ver,
                )
            )

        mixed: list[BellRunRecord] = []
        synth_idx = 0
        for rec in records:
            if synth_idx < len(synthetic):
                mixed.append(synthetic[synth_idx])
                synth_idx += 1
            mixed.append(rec)
        mixed.extend(synthetic[synth_idx:])
        return tuple(mixed)
