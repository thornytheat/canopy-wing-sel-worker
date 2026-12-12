"""Unit tests for chute_fold exact rational reduction and five-state invariance."""

from __future__ import annotations

import random
import unittest

from canopy_wing_sel.chute_fold.service import (
    compare_aggregates,
    empty_channel_state,
    fold_exact_channel,
    fold_microbatch_sequence,
    fold_vector_shard,
    merge_channel_states,
    merge_shard_aggregates,
)
from canopy_wing_sel.dropzone_feed.contracts import CanopySortieRecord, DropzoneWindowSpec
from canopy_wing_sel.dropzone_feed.service import ingest_dropzone_batch, partition_by_airspace_shard
from canopy_wing_sel.wind_rescale.service import fit_wind_profile, rescale_slot_batch


def _build_vectors(count: int = 18) -> list:
    win = DropzoneWindowSpec(1000, 3000)
    rng = random.Random(77)
    shards = ("SHARD-ALPHA", "SHARD-BETA", "SHARD-GAMMA")
    records = []
    for i in range(count):
        records.append(
            CanopySortieRecord(
                sortie_id=f"CF-{i:03d}",
                dropzone_code=f"DZ-{i % 2}",
                shard_id=shards[i % len(shards)],
                slot_seq=i,
                timestamp_sec=1100 + i * 10,
                canopy_sku=("NAV-260", "SAB-150", "VLX-096")[i % 3],
                jumper_tier="LICENSE_B",
                jump_count=200,
                exit_weight_lb=180.0 + rng.uniform(0.0, 45.0),
                canopy_area_sqft=(260.0, 150.0, 96.0)[i % 3],
                aspect_ratio=(2.05, 2.48, 2.84)[i % 3],
                surface_wind_kt=7.0 + rng.uniform(0.0, 5.0),
                surface_gust_kt=10.0 + rng.uniform(0.0, 7.0),
                aloft_shear_kt=4.0 + rng.uniform(0.0, 6.0),
            )
        )
    plan = ingest_dropzone_batch(records, win, microbatch_size=4)
    prof = fit_wind_profile(plan.slots, profile_rev="fold-r1")
    return list(rescale_slot_batch(plan.slots, prof, expected_rev="fold-r1"))


class TestChuteFold(unittest.TestCase):
    def test_large_offset_cancellation_exact_variance(self) -> None:
        base = 1_000_000_000.0
        values = [(base + 0.25, 1.0), (base + 0.5, 1.0), (base + 0.75, 1.0), (base + 1.0, 1.0)]
        state = fold_exact_channel("high_offset_pressure", values)
        summary = state.to_summary()
        self.assertAlmostEqual(summary.mean, base + 0.625, places=8)
        self.assertAlmostEqual(summary.variance, 0.078125, places=12)

    def test_five_state_fold_invariance(self) -> None:
        vecs = _build_vectors(count=18)
        single_agg = fold_microbatch_sequence([[v] for v in vecs], merged_label="SINGLE")
        micro_agg = fold_microbatch_sequence([vecs[i : i + 4] for i in range(0, len(vecs), 4)], merged_label="MICRO")
        full_agg = fold_vector_shard(vecs, shard_label="FULL")

        shuffled = list(vecs)
        random.Random(999).shuffle(shuffled)
        shuf_agg = fold_microbatch_sequence([shuffled[i : i + 5] for i in range(0, len(shuffled), 5)], merged_label="SHUF")

        by_shard: dict[str, list] = {}
        for v in shuffled:
            by_shard.setdefault(v.shard_id, []).append(v)
        sharded_agg = merge_shard_aggregates(
            [fold_vector_shard(items, shard_label=sid) for sid, items in sorted(by_shard.items())],
            merged_label="SHARDED",
        )

        for candidate in (micro_agg, full_agg, shuf_agg, sharded_agg):
            diff = compare_aggregates(single_agg, candidate)
            self.assertTrue(diff.exact_match)
            self.assertEqual(diff.max_mean_residual, 0.0)
            self.assertEqual(diff.max_variance_residual, 0.0)

    def test_channel_merge_associativity_and_identity(self) -> None:
        s1 = fold_exact_channel("gust", [(1e9 + 1.0, 1.0), (1e9 + 2.0, 2.0)])
        s2 = fold_exact_channel("gust", [(1e9 + 4.0, 1.5)])
        s3 = fold_exact_channel("gust", [(1e9 + 8.0, 0.5), (1e9 + 9.0, 1.0)])
        ident = empty_channel_state("gust")

        left_assoc = merge_channel_states(merge_channel_states(s1, s2), s3)
        right_assoc = merge_channel_states(s1, merge_channel_states(s2, s3))
        with_ident = merge_channel_states(ident, left_assoc)

        self.assertEqual(left_assoc.to_summary(), right_assoc.to_summary())
        self.assertEqual(left_assoc.to_summary(), with_ident.to_summary())

    def test_zero_weight_and_masked_vectors_skipped(self) -> None:
        vecs = _build_vectors(count=6)
        weights = {v.canonical_key: (0.0 if idx < 2 else 1.0) for idx, v in enumerate(vecs)}
        agg = fold_vector_shard(vecs, shard_label="WEIGHTED", sample_weights=weights)
        self.assertEqual(agg.active_count, 4)
        self.assertEqual(agg.masked_skipped, 2)

    def test_merge_empty_aggregate_list(self) -> None:
        empty = merge_shard_aggregates([], merged_label="EMPTY")
        self.assertEqual(empty.active_count, 0)
        self.assertEqual(empty.source_shards, ())
        self.assertTrue(all(s.mean == 0.0 and s.variance == 0.0 for s in empty.raw_summaries()))

    def test_mismatched_channel_merge_raises(self) -> None:
        a = fold_exact_channel("gust", [(10.0, 1.0)])
        b = fold_exact_channel("shear", [(5.0, 1.0)])
        with self.assertRaises(ValueError):
            merge_channel_states(a, b)


if __name__ == "__main__":
    unittest.main()
