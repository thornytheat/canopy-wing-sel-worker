"""Unit tests for dropzone_feed intake, half-open window clipping, and padding masks."""

from __future__ import annotations

import unittest

from canopy_wing_sel.dropzone_feed.contracts import CanopySortieRecord, DropzoneWindowSpec
from canopy_wing_sel.dropzone_feed.service import (
    build_canonical_key,
    clip_release_window,
    ingest_dropzone_batch,
    partition_by_airspace_shard,
    parse_sortie_record,
    slice_canonical_microbatches,
)


def _make_record(
    sortie_id: str,
    timestamp_sec: int = 1700000100,
    dropzone_code: str = "DZ-NORTH",
    shard_id: str = "SHARD-N1",
    slot_seq: int = 1,
    canopy_sku: str = "SAB-150",
    exit_weight_lb: float = 195.0,
    canopy_area_sqft: float = 150.0,
    is_padding: bool = False,
) -> CanopySortieRecord:
    return CanopySortieRecord(
        sortie_id=sortie_id,
        dropzone_code=dropzone_code,
        shard_id=shard_id,
        slot_seq=slot_seq,
        timestamp_sec=timestamp_sec,
        canopy_sku=canopy_sku,
        jumper_tier="LICENSE_B",
        jump_count=220,
        exit_weight_lb=exit_weight_lb,
        canopy_area_sqft=canopy_area_sqft,
        aspect_ratio=2.48,
        surface_wind_kt=8.0,
        surface_gust_kt=11.0,
        aloft_shear_kt=5.0,
        is_padding=is_padding,
    )


class TestDropzoneFeed(unittest.TestCase):
    def test_half_open_window_boundary_clipping(self) -> None:
        win = DropzoneWindowSpec(1000, 1300)
        records = [
            _make_record("S-BEFORE", timestamp_sec=999),
            _make_record("S-START", timestamp_sec=1000),
            _make_record("S-MID", timestamp_sec=1150),
            _make_record("S-END", timestamp_sec=1300),
            _make_record("S-AFTER", timestamp_sec=1301),
        ]
        kept, before_cnt, after_cnt = clip_release_window(records, win)
        self.assertEqual([r.sortie_id for r in kept], ["S-START", "S-MID"])
        self.assertEqual(before_cnt, 1)
        self.assertEqual(after_cnt, 2)

    def test_padding_and_non_positive_geometry_masked(self) -> None:
        win = DropzoneWindowSpec(1700000000, 1700000300)
        records = [
            _make_record("S-OK", slot_seq=1),
            _make_record("S-PAD", slot_seq=2, is_padding=True, exit_weight_lb=0.0),
            _make_record("S-ZERO-AREA", slot_seq=3, canopy_area_sqft=0.0),
            _make_record("S-NEG-WT", slot_seq=4, exit_weight_lb=-10.0),
        ]
        plan = ingest_dropzone_batch(records, win, microbatch_size=2)
        self.assertEqual(plan.stats.active_slots, 1)
        self.assertEqual(plan.stats.padding_masked, 1)
        self.assertEqual(plan.stats.invalid_geometry_masked, 2)
        self.assertEqual(plan.active_slots[0].record.sortie_id, "S-OK")
        self.assertAlmostEqual(plan.active_slots[0].wing_loading_psf or 0.0, 1.3, places=6)

    def test_canonical_key_order_independent_of_arrival(self) -> None:
        win = DropzoneWindowSpec(1700000000, 1700000300)
        r1 = _make_record("S-02", dropzone_code="DZ-SOUTH", canopy_sku="NAV-260", slot_seq=2)
        r2 = _make_record("S-01", dropzone_code="DZ-NORTH", canopy_sku="VLX-096", slot_seq=1)
        r3 = _make_record("S-03", dropzone_code="DZ-NORTH", canopy_sku="KAT-120", slot_seq=3)
        plan_a = ingest_dropzone_batch([r1, r2, r3], win, microbatch_size=2)
        plan_b = ingest_dropzone_batch([r3, r1, r2], win, microbatch_size=2)
        self.assertEqual(
            [s.canonical_key for s in plan_a.slots],
            [s.canonical_key for s in plan_b.slots],
        )
        self.assertEqual(build_canonical_key(r3), ("DZ-NORTH", "KAT-120", "S-03", 3))

    def test_microbatch_slicing_and_drop_masked_option(self) -> None:
        win = DropzoneWindowSpec(1700000000, 1700000300)
        records = [
            _make_record(f"S-{i}", slot_seq=i, is_padding=(i % 2 == 0)) for i in range(1, 6)
        ]
        plan = ingest_dropzone_batch(records, win, microbatch_size=2)
        self.assertEqual(len(plan.microbatches), 3)
        active_only = slice_canonical_microbatches(plan.slots, microbatch_size=2, drop_masked_from_batches=True)
        self.assertEqual(sum(mb.active_count for mb in active_only), 3)
        self.assertTrue(all(mb.masked_count == 0 for mb in active_only))

    def test_partition_by_airspace_shard_deterministic(self) -> None:
        win = DropzoneWindowSpec(1700000000, 1700000300)
        records = [
            _make_record("S-1", shard_id="SHARD-B", slot_seq=1),
            _make_record("S-2", shard_id="SHARD-A", slot_seq=2),
            _make_record("S-3", shard_id="SHARD-B", slot_seq=3),
        ]
        plan = ingest_dropzone_batch(records, win, microbatch_size=4)
        by_shard = partition_by_airspace_shard(plan.slots)
        self.assertEqual(list(by_shard.keys()), ["SHARD-A", "SHARD-B"])
        self.assertEqual(len(by_shard["SHARD-B"]), 2)

    def test_invalid_window_and_dict_coercion(self) -> None:
        with self.assertRaises(ValueError):
            DropzoneWindowSpec(2000, 2000)
        rec = parse_sortie_record(
            {
                "sortie_id": "DICT-1",
                "dropzone_code": " dz-west ",
                "canopy_sku": "nav-260",
                "jumper_tier": "UNKNOWN_TIER",
                "exit_weight_lb": 180,
                "canopy_area_sqft": 260,
            }
        )
        self.assertEqual(rec.dropzone_code, "DZ-WEST")
        self.assertEqual(rec.canopy_sku, "NAV-260")
        self.assertEqual(rec.jumper_tier, "STUDENT")


if __name__ == "__main__":
    unittest.main()
