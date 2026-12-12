"""Contracts for anemometer spike fencing and high-wing-loading tail protection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Tuple

CLEARANCE_CLEARED = "CLEARED"
CLEARANCE_PRESERVED_TAIL = "PRESERVED_TAIL"
CLEARANCE_DOWNWEIGHTED = "DOWNWEIGHTED"
CLEARANCE_HOLD_WIND = "HOLD_WIND"
CLEARANCE_QUARANTINED = "QUARANTINED"


@dataclass(frozen=True)
class GustEnvelopePolicy:
    """Safety wind thresholds and pro-swoop high-wing-loading tail criteria."""

    rule_gen: str = "dz-safety-2026-r1"
    student_max_gust_kt: float = 14.0
    licensed_max_gust_kt: float = 24.0
    pro_swoop_max_gust_kt: float = 28.0
    anemometer_spike_delta_kt: float = 19.5
    severe_shear_kt_per_kft: float = 16.0
    pro_swoop_min_jumps: int = 500
    pro_swoop_min_wl_psf: float = 1.70
    pro_swoop_max_wl_psf: float = 2.75
    pro_swoop_min_area_sqft: float = 75.0
    shard_quarantine_ratio: float = 0.60

    def max_gust_for_tier(self, jumper_tier: str) -> float:
        tier = jumper_tier.strip().upper()
        if tier == "STUDENT":
            return self.student_max_gust_kt
        if tier == "PRO_SWOOP":
            return self.pro_swoop_max_gust_kt
        return self.licensed_max_gust_kt

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FenceDecision:
    """Per-slot clearance verdict, effective aggregation weight, and tail status."""

    canonical_key: Tuple[str, str, str, int]
    sortie_id: str
    shard_id: str
    canopy_sku: str
    jumper_tier: str
    clearance: str
    effective_weight: float
    tail_protected: bool
    spike_detected: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("canonical_key", None)
        return data


@dataclass(frozen=True)
class ShardFenceSummary:
    """Batch-level counts of cleared, tail-preserved, downweighted, held, and quarantined slots."""

    total_evaluated: int
    cleared_count: int
    preserved_tail_count: int
    downweighted_count: int
    hold_wind_count: int
    quarantined_count: int
    quarantined_shards: Tuple[str, ...]
    counts_by_clearance: Mapping[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_evaluated": self.total_evaluated,
            "cleared_count": self.cleared_count,
            "preserved_tail_count": self.preserved_tail_count,
            "downweighted_count": self.downweighted_count,
            "hold_wind_count": self.hold_wind_count,
            "quarantined_count": self.quarantined_count,
            "quarantined_shards": list(self.quarantined_shards),
            "counts_by_clearance": dict(self.counts_by_clearance),
        }
