"""Versioned feature scaling with sentinel isolation and extreme-scale protection."""

from .contracts import (
    FEATURE_NAMES, FeatureColumnStats, ProfileRevisionError, ScaledWindVector, WindProfileRevision,
)
from .service import (
    DEFAULT_MISSING_SENTINELS, fit_wind_profile, is_missing_sentinel,
    rescale_single_slot, rescale_slot_batch, soft_saturate_zscore,
)

__all__ = [
    "DEFAULT_MISSING_SENTINELS", "FEATURE_NAMES", "FeatureColumnStats",
    "ProfileRevisionError", "ScaledWindVector", "WindProfileRevision",
    "fit_wind_profile", "is_missing_sentinel", "rescale_single_slot",
    "rescale_slot_batch", "soft_saturate_zscore",
]
