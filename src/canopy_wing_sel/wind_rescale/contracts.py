"""Contracts for versioned wind-field and canopy wing-loading feature scaling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Tuple

FEATURE_NAMES: Tuple[str, str, str, str] = (
    "wing_loading_psf", "surface_gust_kt", "aloft_shear_kt", "aspect_ratio",
)


class ProfileRevisionError(ValueError):
    """Raised when a caller requests scaling with a mismatched profile revision."""


@dataclass(frozen=True)
class FeatureColumnStats:
    """Scale-safe location and spread metadata for one telemetry channel."""

    feature_name: str
    valid_count: int
    missing_count: int
    center: float
    spread: float
    zero_variance: bool
    scale_factor: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WindProfileRevision:
    """Immutable versioned scaling profile bound to a dropzone safety rule era."""

    profile_rev: str
    sentinels: Tuple[float, ...]
    columns: Tuple[FeatureColumnStats, ...]
    saturation_limit: float = 8.0

    def column_by_name(self, name: str) -> FeatureColumnStats:
        for col in self.columns:
            if col.feature_name == name:
                return col
        raise KeyError(f"Unknown feature column: {name}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_rev": self.profile_rev,
            "sentinels": list(self.sentinels),
            "saturation_limit": self.saturation_limit,
            "columns": [col.to_dict() for col in self.columns],
        }


@dataclass(frozen=True)
class ScaledWindVector:
    """Scaled feature tuple with explicit missing-value mask and active flag."""

    canonical_key: Tuple[str, str, str, int]
    sortie_id: str
    dropzone_code: str
    shard_id: str
    canopy_sku: str
    jumper_tier: str
    jump_count: int
    profile_rev: str
    active_mask: bool
    raw_features: Tuple[float, float, float, float]
    scaled_features: Tuple[float, float, float, float]
    valid_mask: Tuple[bool, bool, bool, bool]
    surface_wind_kt: float
    canopy_area_sqft: float
    sensor_fault: bool
    target_preference: float = 0.0

    def valid_dimension_count(self) -> int:
        return sum(1 for flag in self.valid_mask if flag)
