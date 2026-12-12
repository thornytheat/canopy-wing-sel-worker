"""Dropzone telemetry intake, half-open window clipping, padding masking, and micro-batch slicing."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence, Tuple

from .contracts import (
    CanopySortieRecord, DropzoneWindowSpec, IntakeBatchStats,
    MicroBatchSlice, NormalizedSortieSlot, SortiePartitionPlan, VALID_JUMPER_TIERS,
)


def build_canonical_key(record: CanopySortieRecord) -> Tuple[str, str, str, int]:
    """Return deterministic canonical ordering key independent of arrival order."""
    return (
        record.dropzone_code.strip().upper(),
        record.canopy_sku.strip().upper(),
        record.sortie_id.strip(),
        int(record.slot_seq),
    )


def parse_sortie_record(raw: Mapping[str, Any] | CanopySortieRecord) -> CanopySortieRecord:
    """Coerce dict payload or dataclass into validated CanopySortieRecord."""
    if isinstance(raw, CanopySortieRecord):
        return raw
    tier = str(raw.get("jumper_tier", "LICENSE_A")).strip().upper()
    if tier not in VALID_JUMPER_TIERS:
        tier = "STUDENT"
    return CanopySortieRecord(
        sortie_id=str(raw.get("sortie_id", "SORTIE-UNK")).strip(),
        dropzone_code=str(raw.get("dropzone_code", "DZ-MAIN")).strip().upper(),
        shard_id=str(raw.get("shard_id", "SHARD-DEFAULT")).strip(),
        slot_seq=int(raw.get("slot_seq", 0)),
        timestamp_sec=int(raw.get("timestamp_sec", 0)),
        canopy_sku=str(raw.get("canopy_sku", "NAV-260")).strip().upper(),
        jumper_tier=tier,
        jump_count=max(0, int(raw.get("jump_count", 0))),
        exit_weight_lb=float(raw.get("exit_weight_lb", 0.0)),
        canopy_area_sqft=float(raw.get("canopy_area_sqft", 0.0)),
        aspect_ratio=float(raw.get("aspect_ratio", 2.2)),
        surface_wind_kt=float(raw.get("surface_wind_kt", 0.0)),
        surface_gust_kt=float(raw.get("surface_gust_kt", 0.0)),
        aloft_shear_kt=float(raw.get("aloft_shear_kt", 0.0)),
        is_padding=bool(raw.get("is_padding", False)),
        sensor_fault=bool(raw.get("sensor_fault", False)),
        target_preference=float(raw.get("target_preference", 0.0)),
    )


def _evaluate_slot_mask(record: CanopySortieRecord) -> Tuple[bool, str, float | None]:
    if record.is_padding:
        return False, "padding_slot", None
    if not record.canopy_sku or record.canopy_sku in {"PAD", "EMPTY", "NONE"}:
        return False, "padding_sku", None
    if not (math.isfinite(record.exit_weight_lb) and math.isfinite(record.canopy_area_sqft)):
        return False, "non_finite_geometry", None
    if record.exit_weight_lb <= 0.0 or record.canopy_area_sqft <= 0.0:
        return False, "non_positive_geometry", None
    wing_loading = record.exit_weight_lb / record.canopy_area_sqft
    if not math.isfinite(wing_loading) or wing_loading <= 0.0:
        return False, "invalid_wing_loading", None
    return True, "", wing_loading


def clip_release_window(
    records: Iterable[Mapping[str, Any] | CanopySortieRecord],
    window: DropzoneWindowSpec,
) -> Tuple[list[CanopySortieRecord], int, int]:
    """Filter records strictly into half-open release window [start, end)."""
    kept: list[CanopySortieRecord] = []
    before_count, after_or_end_count = 0, 0
    for item in records:
        rec = parse_sortie_record(item)
        if window.allow_unbounded:
            kept.append(rec)
        elif rec.timestamp_sec < window.window_start_sec:
            before_count += 1
        elif rec.timestamp_sec >= window.window_end_sec:
            after_or_end_count += 1
        else:
            kept.append(rec)
    return kept, before_count, after_or_end_count


def slice_canonical_microbatches(
    slots: Sequence[NormalizedSortieSlot],
    microbatch_size: int,
    drop_masked_from_batches: bool = False,
) -> Tuple[MicroBatchSlice, ...]:
    """Slice canonically sorted slots into deterministic micro-batches."""
    if microbatch_size <= 0:
        raise ValueError(f"microbatch_size must be positive, got {microbatch_size}")
    ordered = sorted(slots, key=lambda item: item.canonical_key)
    selected = [s for s in ordered if s.active_mask] if drop_masked_from_batches else ordered
    if not selected:
        return ()
    chunks: list[MicroBatchSlice] = []
    for idx in range(0, len(selected), microbatch_size):
        chunk = tuple(selected[idx : idx + microbatch_size])
        shard_ids = tuple(sorted({slot.record.shard_id for slot in chunk}))
        active_cnt = sum(1 for slot in chunk if slot.active_mask)
        chunks.append(MicroBatchSlice(len(chunks), shard_ids, chunk, active_cnt, len(chunk) - active_cnt))
    return tuple(chunks)


def partition_by_airspace_shard(
    slots: Sequence[NormalizedSortieSlot],
) -> dict[str, Tuple[NormalizedSortieSlot, ...]]:
    """Group slots by airspace shard_id in canonical order."""
    grouped: dict[str, list[NormalizedSortieSlot]] = {}
    for slot in sorted(slots, key=lambda item: item.canonical_key):
        grouped.setdefault(slot.record.shard_id, []).append(slot)
    return {sid: tuple(items) for sid, items in sorted(grouped.items())}


def ingest_dropzone_batch(
    records: Iterable[Mapping[str, Any] | CanopySortieRecord],
    window: DropzoneWindowSpec,
    microbatch_size: int = 8,
) -> SortiePartitionPlan:
    """End-to-end intake: parse, half-open clip, mask empty slots, canonicalize, and slice."""
    materialized = [parse_sortie_record(item) for item in records]
    in_window, before_cnt, after_cnt = clip_release_window(materialized, window)

    normalized: list[NormalizedSortieSlot] = []
    padding_masked, invalid_geo_masked = 0, 0
    shard_counts: dict[str, int] = {}

    for rec in in_window:
        active, reason, wl = _evaluate_slot_mask(rec)
        if not active:
            if reason in {"padding_slot", "padding_sku"}:
                padding_masked += 1
            else:
                invalid_geo_masked += 1
        else:
            shard_counts[rec.shard_id] = shard_counts.get(rec.shard_id, 0) + 1
        normalized.append(NormalizedSortieSlot(build_canonical_key(rec), rec, active, reason, wl))

    ordered_slots = tuple(sorted(normalized, key=lambda item: item.canonical_key))
    active_only = tuple(slot for slot in ordered_slots if slot.active_mask)
    microbatches = slice_canonical_microbatches(ordered_slots, microbatch_size=microbatch_size)
    stats = IntakeBatchStats(
        total_received=len(materialized),
        in_window_count=len(in_window),
        clipped_before_window=before_cnt,
        clipped_at_or_after_end=after_cnt,
        active_slots=len(active_only),
        padding_masked=padding_masked,
        invalid_geometry_masked=invalid_geo_masked,
        shard_counts=dict(sorted(shard_counts.items())),
    )
    return SortiePartitionPlan(window, ordered_slots, active_only, microbatches, stats)
