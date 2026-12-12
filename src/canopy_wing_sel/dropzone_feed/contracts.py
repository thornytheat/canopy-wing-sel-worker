"""Data contracts for dropzone wind-field telemetry and canopy sortie batches."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Tuple

VALID_JUMPER_TIERS: Tuple[str, ...] = ("STUDENT", "LICENSE_A", "LICENSE_B", "LICENSE_D", "PRO_SWOOP")
TIER_RANK_ORDER: Mapping[str, int] = {tier: idx for idx, tier in enumerate(VALID_JUMPER_TIERS)}


@dataclass(frozen=True)
class DropzoneWindowSpec:
    """Half-open dispatch time window [window_start_sec, window_end_sec)."""

    window_start_sec: int
    window_end_sec: int
    allow_unbounded: bool = False

    def __post_init__(self) -> None:
        if not self.allow_unbounded and self.window_end_sec <= self.window_start_sec:
            raise ValueError(f"Invalid release window: {self.window_end_sec} <= {self.window_start_sec}")

    def contains(self, timestamp_sec: int) -> bool:
        return True if self.allow_unbounded else self.window_start_sec <= timestamp_sec < self.window_end_sec


@dataclass(frozen=True)
class CanopySortieRecord:
    """Single candidate canopy pairing observed on a dropzone lift sortie."""

    sortie_id: str
    dropzone_code: str
    shard_id: str
    slot_seq: int
    timestamp_sec: int
    canopy_sku: str
    jumper_tier: str
    jump_count: int
    exit_weight_lb: float
    canopy_area_sqft: float
    aspect_ratio: float
    surface_wind_kt: float
    surface_gust_kt: float
    aloft_shear_kt: float
    is_padding: bool = False
    sensor_fault: bool = False
    target_preference: float = 0.0

    def derived_wing_loading(self) -> float | None:
        if self.is_padding or self.exit_weight_lb <= 0.0 or self.canopy_area_sqft <= 0.0:
            return None
        return self.exit_weight_lb / self.canopy_area_sqft


@dataclass(frozen=True)
class NormalizedSortieSlot:
    """Window-verified sortie slot tagged with active mask and canonical sort key."""

    canonical_key: Tuple[str, str, str, int]
    record: CanopySortieRecord
    active_mask: bool
    drop_reason: str = ""
    wing_loading_psf: float | None = None


@dataclass(frozen=True)
class MicroBatchSlice:
    """Deterministic micro-batch chunk preserving active slot masks."""

    batch_index: int
    shard_ids: Tuple[str, ...]
    slots: Tuple[NormalizedSortieSlot, ...]
    active_count: int
    masked_count: int


@dataclass(frozen=True)
class IntakeBatchStats:
    """Counters for dropzone intake auditing."""

    total_received: int
    in_window_count: int
    clipped_before_window: int
    clipped_at_or_after_end: int
    active_slots: int
    padding_masked: int
    invalid_geometry_masked: int
    shard_counts: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class SortiePartitionPlan:
    """Canonicalized intake output ready for scaling and sharded reduction."""

    window: DropzoneWindowSpec
    slots: Tuple[NormalizedSortieSlot, ...]
    active_slots: Tuple[NormalizedSortieSlot, ...]
    microbatches: Tuple[MicroBatchSlice, ...]
    stats: IntakeBatchStats

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "window_start_sec": self.window.window_start_sec,
            "window_end_sec": self.window.window_end_sec,
            "total_received": self.stats.total_received,
            "in_window_count": self.stats.in_window_count,
            "clipped_before_window": self.stats.clipped_before_window,
            "clipped_at_or_after_end": self.stats.clipped_at_or_after_end,
            "active_slots": self.stats.active_slots,
            "padding_masked": self.stats.padding_masked,
            "invalid_geometry_masked": self.stats.invalid_geometry_masked,
            "microbatch_count": len(self.microbatches),
            "shard_counts": dict(self.stats.shard_counts),
        }
