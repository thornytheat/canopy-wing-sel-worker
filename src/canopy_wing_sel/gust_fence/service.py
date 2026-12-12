"""Gust spike quarantine, turbulence downweighting, and pro-swoop tail preservation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Tuple

from canopy_wing_sel.wind_rescale.contracts import ScaledWindVector

from .contracts import (
    CLEARANCE_CLEARED, CLEARANCE_DOWNWEIGHTED, CLEARANCE_HOLD_WIND,
    CLEARANCE_PRESERVED_TAIL, CLEARANCE_QUARANTINED,
    FenceDecision, GustEnvelopePolicy, ShardFenceSummary,
)

MAX_PHYSICAL_GUST_KT: float = 65.0
MAX_PHYSICAL_SHEAR_MULT: float = 2.25


def load_envelope_policy(config_path: str | Path | None = None) -> GustEnvelopePolicy:
    """Load gust envelope thresholds from config/wind_envelope.json when available."""
    path = Path(config_path) if config_path else Path(__file__).resolve().parents[3] / "config" / "wind_envelope.json"
    if not path.is_file():
        return GustEnvelopePolicy()
    data: Mapping[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return GustEnvelopePolicy(
        rule_gen=str(data.get("rule_gen", "dz-safety-2026-r1")),
        student_max_gust_kt=float(data.get("student_max_gust_kt", 14.0)),
        licensed_max_gust_kt=float(data.get("licensed_max_gust_kt", 24.0)),
        pro_swoop_max_gust_kt=float(data.get("pro_swoop_max_gust_kt", 28.0)),
        anemometer_spike_delta_kt=float(data.get("anemometer_spike_delta_kt", 19.5)),
        severe_shear_kt_per_kft=float(data.get("severe_shear_kt_per_kft", 16.0)),
        pro_swoop_min_jumps=int(data.get("pro_swoop_min_jumps", 500)),
        pro_swoop_max_wl_psf=float(data.get("pro_swoop_max_wl_psf", 2.75)),
        pro_swoop_min_area_sqft=float(data.get("pro_swoop_min_area_sqft", 75.0)),
    )


def _is_valid_pro_swoop_tail(vector: ScaledWindVector, policy: GustEnvelopePolicy) -> bool:
    if vector.jumper_tier != "PRO_SWOOP" or vector.jump_count < policy.pro_swoop_min_jumps:
        return False
    if not (vector.valid_mask[0] and vector.valid_mask[1] and vector.valid_mask[2]):
        return False
    wl_psf, gust_kt, shear_kt = vector.raw_features[0], vector.raw_features[1], vector.raw_features[2]
    if not (policy.pro_swoop_min_wl_psf <= wl_psf <= policy.pro_swoop_max_wl_psf):
        return False
    if not (policy.pro_swoop_min_area_sqft <= vector.canopy_area_sqft <= 125.0):
        return False
    return gust_kt <= policy.pro_swoop_max_gust_kt and shear_kt <= policy.severe_shear_kt_per_kft


def _make_decision(
    vec: ScaledWindVector, clearance: str, weight: float, tail: bool, spike: bool, reason: str
) -> FenceDecision:
    return FenceDecision(
        vec.canonical_key, vec.sortie_id, vec.shard_id, vec.canopy_sku,
        vec.jumper_tier, clearance, weight, tail, spike, reason,
    )


def evaluate_vector_fence(vector: ScaledWindVector, policy: GustEnvelopePolicy) -> FenceDecision:
    """Classify a single scaled telemetry vector into safety clearance and effective weight."""
    if not vector.active_mask:
        return _make_decision(vector, CLEARANCE_QUARANTINED, 0.0, False, False, "masked_padding_slot")
    if vector.sensor_fault:
        return _make_decision(vector, CLEARANCE_QUARANTINED, 0.0, False, True, "anemometer_sensor_fault")

    gust_kt = vector.raw_features[1] if vector.valid_mask[1] else 0.0
    shear_kt = vector.raw_features[2] if vector.valid_mask[2] else 0.0
    surface_kt = vector.surface_wind_kt if math.isfinite(vector.surface_wind_kt) else 0.0
    gust_spread = gust_kt - max(0.0, surface_kt)

    if (
        gust_kt > MAX_PHYSICAL_GUST_KT
        or gust_spread > policy.anemometer_spike_delta_kt
        or shear_kt > policy.severe_shear_kt_per_kft * MAX_PHYSICAL_SHEAR_MULT
    ):
        return _make_decision(vector, CLEARANCE_QUARANTINED, 0.0, False, True, "anemometer_gust_or_shear_spike")

    if _is_valid_pro_swoop_tail(vector, policy):
        return _make_decision(vector, CLEARANCE_PRESERVED_TAIL, 1.0, True, False, "pro_swoop_high_wl_tail_preserved")

    tier_limit = policy.max_gust_for_tier(vector.jumper_tier)
    if vector.valid_mask[1] and gust_kt > tier_limit:
        return _make_decision(
            vector, CLEARANCE_HOLD_WIND, 0.1, False, False, f"gust_above_{vector.jumper_tier.lower()}_ceiling"
        )

    shear_excess = max(0.0, shear_kt - policy.severe_shear_kt_per_kft)
    spread_excess = max(0.0, gust_spread - 0.65 * policy.anemometer_spike_delta_kt)
    if shear_excess > 0.0 or spread_excess > 0.0:
        ratio = (shear_excess / max(1.0, policy.severe_shear_kt_per_kft)) + (
            spread_excess / max(1.0, policy.anemometer_spike_delta_kt)
        )
        wt = round(max(0.15, min(0.75, 1.0 / (1.0 + 2.0 * ratio))), 6)
        return _make_decision(vector, CLEARANCE_DOWNWEIGHTED, wt, False, False, "elevated_gust_spread_or_shear")

    return _make_decision(vector, CLEARANCE_CLEARED, 1.0, False, False, "within_safety_envelope")


def evaluate_batch_fence(
    vectors: Iterable[ScaledWindVector],
    policy: GustEnvelopePolicy,
) -> Tuple[Tuple[FenceDecision, ...], dict[Tuple[str, str, str, int], float], ShardFenceSummary]:
    """Evaluate all vectors, quarantine spike-corrupted shards, and emit weight map."""
    ordered = sorted(vectors, key=lambda item: item.canonical_key)
    preliminary = [evaluate_vector_fence(vec, policy) for vec in ordered]

    shard_active: dict[str, int] = {}
    shard_spikes: dict[str, int] = {}
    for vec, dec in zip(ordered, preliminary):
        if vec.active_mask:
            shard_active[vec.shard_id] = shard_active.get(vec.shard_id, 0) + 1
            if dec.spike_detected:
                shard_spikes[vec.shard_id] = shard_spikes.get(vec.shard_id, 0) + 1

    corrupted_shards = {
        sid for sid, cnt in shard_active.items()
        if cnt >= 2 and (shard_spikes.get(sid, 0) / cnt) >= policy.shard_quarantine_ratio
    }

    final_decisions: list[FenceDecision] = []
    weights_by_key: dict[Tuple[str, str, str, int], float] = {}
    counts = {
        CLEARANCE_CLEARED: 0, CLEARANCE_PRESERVED_TAIL: 0, CLEARANCE_DOWNWEIGHTED: 0,
        CLEARANCE_HOLD_WIND: 0, CLEARANCE_QUARANTINED: 0,
    }
    for vec, dec in zip(ordered, preliminary):
        if vec.active_mask and vec.shard_id in corrupted_shards and not dec.tail_protected:
            dec = _make_decision(vec, CLEARANCE_QUARANTINED, 0.0, False, True, "corrupted_mast_shard_quarantined")
        final_decisions.append(dec)
        weights_by_key[dec.canonical_key] = dec.effective_weight
        counts[dec.clearance] = counts.get(dec.clearance, 0) + 1

    summary = ShardFenceSummary(
        len(final_decisions), counts[CLEARANCE_CLEARED], counts[CLEARANCE_PRESERVED_TAIL],
        counts[CLEARANCE_DOWNWEIGHTED], counts[CLEARANCE_HOLD_WIND], counts[CLEARANCE_QUARANTINED],
        tuple(sorted(corrupted_shards)), counts,
    )
    return tuple(final_decisions), weights_by_key, summary
