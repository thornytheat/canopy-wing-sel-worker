"""Scale-safe feature fitting and transformation for canopy wing-loading telemetry."""

from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple

from canopy_wing_sel.dropzone_feed.contracts import NormalizedSortieSlot

from .contracts import (
    FEATURE_NAMES, FeatureColumnStats, ProfileRevisionError, ScaledWindVector, WindProfileRevision,
)

DEFAULT_MISSING_SENTINELS: Tuple[float, ...] = (-999.0, -9999.0, 99999.0)
MIN_SPREAD_FLOOR: float = 1e-300


def is_missing_sentinel(value: float | None, sentinels: Sequence[float] = DEFAULT_MISSING_SENTINELS) -> bool:
    """Return True if value is None, NaN, Inf, or matches a configured missing sentinel."""
    if value is None or not isinstance(value, (int, float)):
        return True
    if math.isnan(value) or math.isinf(value):
        return True
    return any(value == marker for marker in sentinels)


def _extract_raw_quad(slot: NormalizedSortieSlot) -> Tuple[float, float, float, float]:
    wl = slot.wing_loading_psf if slot.wing_loading_psf is not None else -999.0
    rec = slot.record
    return (float(wl), float(rec.surface_gust_kt), float(rec.aloft_shear_kt), float(rec.aspect_ratio))


def _scale_safe_center_and_spread(values: Sequence[float]) -> Tuple[float, float, float, bool]:
    """Compute center and RMS spread safely across extreme magnitudes (1e120 to 1e-120)."""
    count = len(values)
    if count == 0:
        return 0.0, 0.0, 1.0, True
    max_mag = max(abs(v) for v in values)
    if max_mag == 0.0:
        return 0.0, 0.0, 1.0, True

    scaled_vals = [v / max_mag for v in values]
    scaled_mean = math.fsum(scaled_vals) / count
    center = scaled_mean * max_mag

    deviations = [v - scaled_mean for v in scaled_vals]
    max_dev = max(abs(d) for d in deviations)
    if max_dev <= 1e-15:
        return center, 0.0, max_mag, True

    norm_devs = [d / max_dev for d in deviations]
    rms_norm = math.sqrt(math.fsum(u * u for u in norm_devs) / count)
    spread = rms_norm * max_dev * max_mag
    zero_var = (not math.isfinite(spread)) or spread <= MIN_SPREAD_FLOOR
    return center, (0.0 if zero_var else spread), max_mag, zero_var


def soft_saturate_zscore(z_val: float, limit: float = 8.0) -> float:
    """Smoothly compress extreme standardized magnitudes while preserving sign and ordering."""
    if not math.isfinite(z_val):
        return 0.0
    if limit <= 0.0 or abs(z_val) <= limit:
        return z_val
    return math.copysign(limit + math.log1p(abs(z_val) - limit), z_val)


def fit_wind_profile(
    slots: Iterable[NormalizedSortieSlot],
    profile_rev: str = "dz-profile-r1",
    sentinels: Sequence[float] = DEFAULT_MISSING_SENTINELS,
    saturation_limit: float = 8.0,
) -> WindProfileRevision:
    """Fit immutable versioned channel stats over active non-sentinel observations."""
    sentinel_tuple = tuple(float(s) for s in sentinels)
    buckets: list[list[float]] = [[], [], [], []]
    missing_counts = [0, 0, 0, 0]

    for slot in sorted((s for s in slots if s.active_mask), key=lambda item: item.canonical_key):
        for idx, val in enumerate(_extract_raw_quad(slot)):
            if is_missing_sentinel(val, sentinel_tuple):
                missing_counts[idx] += 1
            else:
                buckets[idx].append(val)

    col_stats = []
    for idx, feat_name in enumerate(FEATURE_NAMES):
        center, spread, scale_factor, zero_var = _scale_safe_center_and_spread(buckets[idx])
        col_stats.append(
            FeatureColumnStats(feat_name, len(buckets[idx]), missing_counts[idx], center, spread, zero_var, scale_factor)
        )
    return WindProfileRevision(profile_rev, sentinel_tuple, tuple(col_stats), saturation_limit)


def _scale_single_channel(
    value: float, col: FeatureColumnStats, sentinels: Tuple[float, ...], saturation_limit: float
) -> Tuple[float, bool]:
    if is_missing_sentinel(value, sentinels):
        return 0.0, False
    if col.zero_variance or col.spread <= MIN_SPREAD_FLOOR:
        return 0.0, True
    scale = col.scale_factor if col.scale_factor > 0.0 else 1.0
    denom = col.spread / scale
    if denom <= MIN_SPREAD_FLOOR:
        return 0.0, True
    z_raw = ((value / scale) - (col.center / scale)) / denom
    if not math.isfinite(z_raw):
        return 0.0, False
    return soft_saturate_zscore(z_raw, limit=saturation_limit), True


def rescale_single_slot(
    slot: NormalizedSortieSlot,
    profile: WindProfileRevision,
    expected_rev: str | None = None,
) -> ScaledWindVector:
    """Transform one sortie slot under a version-checked WindProfileRevision."""
    if expected_rev is not None and profile.profile_rev != expected_rev:
        raise ProfileRevisionError(f"Profile revision mismatch: expected {expected_rev}, got {profile.profile_rev}")
    raw_quad = _extract_raw_quad(slot)
    rec = slot.record
    if not slot.active_mask:
        return ScaledWindVector(
            slot.canonical_key, rec.sortie_id, rec.dropzone_code, rec.shard_id, rec.canopy_sku,
            rec.jumper_tier, rec.jump_count, profile.profile_rev, False, raw_quad,
            (0.0, 0.0, 0.0, 0.0), (False, False, False, False),
            rec.surface_wind_kt, rec.canopy_area_sqft, rec.sensor_fault, rec.target_preference,
        )

    pairs = [
        _scale_single_channel(raw_quad[i], profile.columns[i], profile.sentinels, profile.saturation_limit)
        for i in range(4)
    ]
    return ScaledWindVector(
        slot.canonical_key, rec.sortie_id, rec.dropzone_code, rec.shard_id, rec.canopy_sku,
        rec.jumper_tier, rec.jump_count, profile.profile_rev, True, raw_quad,
        (pairs[0][0], pairs[1][0], pairs[2][0], pairs[3][0]),
        (pairs[0][1], pairs[1][1], pairs[2][1], pairs[3][1]),
        rec.surface_wind_kt, rec.canopy_area_sqft, rec.sensor_fault, rec.target_preference,
    )


def rescale_slot_batch(
    slots: Iterable[NormalizedSortieSlot],
    profile: WindProfileRevision,
    expected_rev: str | None = None,
) -> Tuple[ScaledWindVector, ...]:
    """Deterministically transform a batch of sortie slots under strict profile versioning."""
    if expected_rev is not None and profile.profile_rev != expected_rev:
        raise ProfileRevisionError(f"Profile revision mismatch: expected {expected_rev}, got {profile.profile_rev}")
    ordered = sorted(slots, key=lambda item: item.canonical_key)
    return tuple(rescale_single_slot(slot, profile, expected_rev=expected_rev) for slot in ordered)
