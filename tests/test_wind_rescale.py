"""Unit tests for wind_rescale versioned scaling, sentinel isolation, and extreme scales."""

from __future__ import annotations

import math
import unittest

from canopy_wing_sel.dropzone_feed.contracts import CanopySortieRecord, DropzoneWindowSpec
from canopy_wing_sel.dropzone_feed.service import ingest_dropzone_batch
from canopy_wing_sel.wind_rescale.contracts import ProfileRevisionError
from canopy_wing_sel.wind_rescale.service import (
    fit_wind_profile,
    is_missing_sentinel,
    rescale_single_slot,
    rescale_slot_batch,
    soft_saturate_zscore,
)


def _slot_batch(specs: list[tuple[float, float, float, float, bool]]) -> tuple:
    win = DropzoneWindowSpec(1000, 2000)
    records = []
    for idx, (wl_wt, gust, shear, ar, is_pad) in enumerate(specs):
        records.append(
            CanopySortieRecord(
                sortie_id=f"SC-{idx:02d}",
                dropzone_code="DZ-MAIN",
                shard_id="SHARD-1",
                slot_seq=idx,
                timestamp_sec=1100 + idx,
                canopy_sku="SAB-150",
                jumper_tier="LICENSE_B",
                jump_count=200,
                exit_weight_lb=wl_wt,
                canopy_area_sqft=100.0,
                aspect_ratio=ar,
                surface_wind_kt=6.0,
                surface_gust_kt=gust,
                aloft_shear_kt=shear,
                is_padding=is_pad,
            )
        )
    return ingest_dropzone_batch(records, win, microbatch_size=8).slots


class TestWindRescale(unittest.TestCase):
    def test_missing_sentinel_isolation_during_fit_and_transform(self) -> None:
        slots = _slot_batch(
            [
                (120.0, 10.0, 5.0, 2.4, False),
                (140.0, -999.0, 7.0, 2.6, False),
                (160.0, 14.0, float("nan"), 2.8, False),
            ]
        )
        profile = fit_wind_profile(slots, profile_rev="rev-sentinel-1")
        gust_col = profile.column_by_name("surface_gust_kt")
        shear_col = profile.column_by_name("aloft_shear_kt")
        self.assertEqual(gust_col.valid_count, 2)
        self.assertEqual(gust_col.missing_count, 1)
        self.assertAlmostEqual(gust_col.center, 12.0, places=6)
        self.assertEqual(shear_col.missing_count, 1)

        vecs = rescale_slot_batch(slots, profile, expected_rev="rev-sentinel-1")
        missing_gust_vec = next(v for v in vecs if v.sortie_id == "SC-01")
        self.assertFalse(missing_gust_vec.valid_mask[1])
        self.assertEqual(missing_gust_vec.scaled_features[1], 0.0)
        self.assertTrue(all(math.isfinite(x) for x in missing_gust_vec.scaled_features))

    def test_extreme_large_and_tiny_scales_no_overflow_or_underflow(self) -> None:
        slots = _slot_batch(
            [
                (100.0, 1e120, 1e-120, 2.2, False),
                (120.0, 2e120, 2e-120, 2.4, False),
                (140.0, 3e120, 3e-120, 2.6, False),
            ]
        )
        profile = fit_wind_profile(slots, profile_rev="rev-extreme")
        gust_col = profile.column_by_name("surface_gust_kt")
        shear_col = profile.column_by_name("aloft_shear_kt")
        self.assertFalse(gust_col.zero_variance)
        self.assertFalse(shear_col.zero_variance)
        self.assertTrue(math.isfinite(gust_col.spread))
        self.assertTrue(math.isfinite(shear_col.spread))

        vecs = rescale_slot_batch(slots, profile, expected_rev="rev-extreme")
        self.assertAlmostEqual(vecs[0].scaled_features[1], -vecs[2].scaled_features[1], places=6)
        self.assertAlmostEqual(vecs[1].scaled_features[2], 0.0, places=6)
        self.assertTrue(all(math.isfinite(x) for v in vecs for x in v.scaled_features))

    def test_zero_variance_column_maps_safely_to_zero(self) -> None:
        slots = _slot_batch(
            [
                (150.0, 12.0, 6.0, 2.5, False),
                (150.0, 12.0, 6.0, 2.5, False),
                (150.0, 12.0, 6.0, 2.5, False),
            ]
        )
        profile = fit_wind_profile(slots, profile_rev="rev-const")
        self.assertTrue(all(col.zero_variance for col in profile.columns))
        vecs = rescale_slot_batch(slots, profile, expected_rev="rev-const")
        for vec in vecs:
            self.assertEqual(vec.scaled_features, (0.0, 0.0, 0.0, 0.0))
            self.assertEqual(vec.valid_mask, (True, True, True, True))

    def test_profile_revision_mismatch_rejected(self) -> None:
        slots = _slot_batch([(120.0, 10.0, 5.0, 2.4, False), (150.0, 14.0, 7.0, 2.6, False)])
        profile = fit_wind_profile(slots, profile_rev="rev-v1")
        with self.assertRaises(ProfileRevisionError):
            rescale_slot_batch(slots, profile, expected_rev="rev-v2")
        with self.assertRaises(ProfileRevisionError):
            rescale_single_slot(slots[0], profile, expected_rev="rev-v2")

    def test_padding_slots_never_contaminate_profile_or_outputs(self) -> None:
        slots = _slot_batch(
            [
                (100.0, 10.0, 4.0, 2.2, False),
                (140.0, 14.0, 8.0, 2.6, False),
                (0.0, 999.0, 999.0, 0.0, True),
            ]
        )
        profile = fit_wind_profile(slots, profile_rev="rev-pad")
        self.assertAlmostEqual(profile.column_by_name("surface_gust_kt").center, 12.0, places=6)
        vecs = rescale_slot_batch(slots, profile, expected_rev="rev-pad")
        pad_vec = next(v for v in vecs if not v.active_mask)
        self.assertEqual(pad_vec.scaled_features, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(pad_vec.valid_mask, (False, False, False, False))

    def test_soft_saturation_and_sentinel_detector(self) -> None:
        self.assertTrue(is_missing_sentinel(-999.0))
        self.assertTrue(is_missing_sentinel(float("inf")))
        self.assertTrue(is_missing_sentinel(None))
        self.assertFalse(is_missing_sentinel(12.5))
        s_pos = soft_saturate_zscore(100.0, limit=8.0)
        s_neg = soft_saturate_zscore(-100.0, limit=8.0)
        self.assertGreater(s_pos, 8.0)
        self.assertLess(s_pos, 15.0)
        self.assertAlmostEqual(s_pos, -s_neg, places=10)


if __name__ == "__main__":
    unittest.main()
