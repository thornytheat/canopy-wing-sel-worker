"""Unit tests for wing_ranker rule-generation gradient isolation, clipping, and ranking."""

from __future__ import annotations

import unittest

from canopy_wing_sel.chute_fold.service import fold_vector_shard
from canopy_wing_sel.dropzone_feed.contracts import CanopySortieRecord, DropzoneWindowSpec
from canopy_wing_sel.dropzone_feed.service import ingest_dropzone_batch
from canopy_wing_sel.gust_fence.contracts import GustEnvelopePolicy
from canopy_wing_sel.gust_fence.service import evaluate_batch_fence
from canopy_wing_sel.wind_rescale.service import fit_wind_profile, rescale_slot_batch
from canopy_wing_sel.wing_ranker.contracts import RankerHyperParams, RuleGenerationMismatchError
from canopy_wing_sel.wing_ranker.service import CanopyRankerEngine, load_canopy_catalog


def _sample_pipeline_inputs() -> tuple:
    win = DropzoneWindowSpec(1000, 2000)
    records = [
        CanopySortieRecord(
            sortie_id="WR-1",
            dropzone_code="DZ-MAIN",
            shard_id="SHARD-1",
            slot_seq=1,
            timestamp_sec=1100,
            canopy_sku="NAV-260",
            jumper_tier="STUDENT",
            jump_count=15,
            exit_weight_lb=190.0,
            canopy_area_sqft=260.0,
            aspect_ratio=2.05,
            surface_wind_kt=7.0,
            surface_gust_kt=10.0,
            aloft_shear_kt=4.0,
            target_preference=0.8,
        ),
        CanopySortieRecord(
            sortie_id="WR-2",
            dropzone_code="DZ-MAIN",
            shard_id="SHARD-1",
            slot_seq=2,
            timestamp_sec=1120,
            canopy_sku="SAB-150",
            jumper_tier="LICENSE_B",
            jump_count=260,
            exit_weight_lb=202.0,
            canopy_area_sqft=150.0,
            aspect_ratio=2.48,
            surface_wind_kt=9.0,
            surface_gust_kt=13.0,
            aloft_shear_kt=6.0,
            target_preference=0.9,
        ),
        CanopySortieRecord(
            sortie_id="WR-3",
            dropzone_code="DZ-MAIN",
            shard_id="SHARD-2",
            slot_seq=3,
            timestamp_sec=1140,
            canopy_sku="VLX-096",
            jumper_tier="PRO_SWOOP",
            jump_count=980,
            exit_weight_lb=216.0,
            canopy_area_sqft=96.0,
            aspect_ratio=2.84,
            surface_wind_kt=12.0,
            surface_gust_kt=19.0,
            aloft_shear_kt=8.0,
            target_preference=1.1,
        ),
    ]
    plan = ingest_dropzone_batch(records, win, microbatch_size=2)
    prof = fit_wind_profile(plan.slots, profile_rev="wr-r1")
    vecs = rescale_slot_batch(plan.slots, prof, expected_rev="wr-r1")
    decisions, weights, _ = evaluate_batch_fence(vecs, GustEnvelopePolicy())
    agg = fold_vector_shard(vecs, shard_label="WR", sample_weights=weights)
    return vecs, decisions, weights, agg


class TestWingRanker(unittest.TestCase):
    def test_rule_generation_switch_clears_pending_gradient_buffer(self) -> None:
        vecs, _, weights, _ = _sample_pipeline_inputs()
        engine = CanopyRankerEngine(rule_gen="dz-safety-2026-r1")
        added = engine.accumulate_microbatch(vecs, weights, rule_gen="dz-safety-2026-r1")
        self.assertEqual(added, 3)
        self.assertEqual(engine.snapshot().pending_accum_samples, 3)

        audit = engine.switch_rule_generation("dz-safety-2026-r2")
        self.assertEqual(audit.discarded_pending_samples, 3)
        self.assertEqual(engine.snapshot().pending_accum_samples, 0)
        self.assertEqual(engine.snapshot().generation_resets, 1)

        noop = engine.commit_accumulated_step()
        self.assertEqual(noop.action, "noop_empty_buffer")
        self.assertEqual(engine.snapshot().step_count, 0)

    def test_mismatched_rule_generation_raises_error(self) -> None:
        vecs, _, weights, _ = _sample_pipeline_inputs()
        engine = CanopyRankerEngine(rule_gen="dz-safety-2026-r1")
        with self.assertRaises(RuleGenerationMismatchError):
            engine.accumulate_microbatch(vecs, weights, rule_gen="dz-safety-2026-r2")

    def test_microbatch_accumulation_identical_to_full_batch_step(self) -> None:
        vecs, _, weights, _ = _sample_pipeline_inputs()
        full_engine = CanopyRankerEngine(rule_gen="dz-safety-2026-r1")
        full_engine.accumulate_microbatch(vecs, weights, rule_gen="dz-safety-2026-r1")
        full_engine.commit_accumulated_step()

        mb_engine = CanopyRankerEngine(rule_gen="dz-safety-2026-r1")
        for item in reversed(vecs):
            mb_engine.accumulate_microbatch([item], weights, rule_gen="dz-safety-2026-r1")
        mb_engine.commit_accumulated_step()

        self.assertEqual(full_engine.snapshot().weights, mb_engine.snapshot().weights)
        self.assertEqual(full_engine.snapshot().bias, mb_engine.snapshot().bias)

    def test_gradient_norm_clipping_bounds_extreme_targets(self) -> None:
        vecs, _, weights, _ = _sample_pipeline_inputs()
        extreme_vecs = [
            type(v)(**{**v.__dict__, "target_preference": 5000.0}) for v in vecs
        ]
        params = RankerHyperParams(learning_rate=0.1, grad_clip_norm=0.5)
        engine = CanopyRankerEngine(rule_gen="dz-safety-2026-r1", params=params)
        engine.accumulate_microbatch(extreme_vecs, weights, rule_gen="dz-safety-2026-r1")
        audit = engine.commit_accumulated_step()
        self.assertGreater(audit.raw_grad_norm, 0.5)
        self.assertLessEqual(audit.clipped_grad_norm, 0.500001)

    def test_deterministic_candidate_ranking_and_tie_break(self) -> None:
        vecs, decisions, _, agg = _sample_pipeline_inputs()
        engine = CanopyRankerEngine(rule_gen="dz-safety-2026-r1")
        ranked_a = engine.rank_candidates(vecs, decisions, aggregate=agg)
        ranked_b = engine.rank_candidates(list(reversed(vecs)), list(reversed(decisions)), aggregate=agg)
        self.assertEqual(ranked_a, ranked_b)
        self.assertEqual([c.rank for c in ranked_a], [1, 2, 3])
        self.assertTrue(all(c.rule_gen == "dz-safety-2026-r1" for c in ranked_a))

    def test_canopy_catalog_loaded_from_config(self) -> None:
        catalog = load_canopy_catalog()
        self.assertIn("NAV-260", catalog)
        self.assertIn("VLX-096", catalog)
        self.assertAlmostEqual(catalog["VLX-096"].area_sqft, 96.0)


if __name__ == "__main__":
    unittest.main()
