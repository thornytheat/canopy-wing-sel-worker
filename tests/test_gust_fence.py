"""Unit tests for gust_fence spike quarantine, turbulence downweighting, and pro-swoop tails."""

from __future__ import annotations

import unittest

from canopy_wing_sel.dropzone_feed.contracts import CanopySortieRecord, DropzoneWindowSpec
from canopy_wing_sel.dropzone_feed.service import ingest_dropzone_batch
from canopy_wing_sel.gust_fence.contracts import (
    CLEARANCE_DOWNWEIGHTED, CLEARANCE_HOLD_WIND, CLEARANCE_PRESERVED_TAIL,
    CLEARANCE_QUARANTINED, GustEnvelopePolicy,
)
from canopy_wing_sel.gust_fence.service import evaluate_batch_fence, evaluate_vector_fence, load_envelope_policy
from canopy_wing_sel.wind_rescale.service import fit_wind_profile, rescale_slot_batch


def _rec(
    sid: str, shard: str = "SHARD-1", seq: int = 1, sku: str = "SAB-150", tier: str = "LICENSE_B",
    jumps: int = 200, wt: float = 195.0, area: float = 150.0, ar: float = 2.48,
    wind: float = 8.0, gust: float = 12.0, shear: float = 5.0, fault: bool = False,
) -> CanopySortieRecord:
    return CanopySortieRecord(
        sid, "DZ-COAST", shard, seq, 1100 + seq * 10, sku, tier, jumps, wt, area, ar, wind, gust, shear, False, fault
    )


def _vectors_from(records: list[CanopySortieRecord]) -> tuple:
    plan = ingest_dropzone_batch(records, DropzoneWindowSpec(1000, 2000), microbatch_size=8)
    prof = fit_wind_profile(plan.slots, profile_rev="fence-test")
    return rescale_slot_batch(plan.slots, prof, expected_rev="fence-test")


class TestGustFence(unittest.TestCase):
    def test_pro_swoop_high_wing_loading_tail_preserved_at_full_weight(self) -> None:
        policy = GustEnvelopePolicy()
        records = [
            _rec("SWOOP-1", "SHARD-PRO", 1, "VLX-096", "PRO_SWOOP", 1250, 220.0, 96.0, 2.84, 14.0, 21.0, 9.0),
            _rec("STD-1", "SHARD-PRO", 2, "NAV-260", "STUDENT", 12, 190.0, 260.0, 2.05, 8.0, 10.5, 4.0),
        ]
        decisions, weights, summary = evaluate_batch_fence(_vectors_from(records), policy)
        swoop_dec = next(d for d in decisions if d.sortie_id == "SWOOP-1")
        self.assertEqual(swoop_dec.clearance, CLEARANCE_PRESERVED_TAIL)
        self.assertTrue(swoop_dec.tail_protected)
        self.assertEqual(weights[swoop_dec.canonical_key], 1.0)
        self.assertEqual(summary.preserved_tail_count, 1)

    def test_anemometer_spike_and_sensor_fault_quarantined(self) -> None:
        policy = GustEnvelopePolicy()
        records = [
            _rec("SPIKE-GUST", "SHARD-1", 1, wind=7.0, gust=38.0, shear=6.0),
            _rec("FAULT-MAST", "SHARD-2", 2, sku="SIL-190", tier="LICENSE_A", jumps=90, wt=190.0, area=190.0, fault=True),
        ]
        decisions, weights, _ = evaluate_batch_fence(_vectors_from(records), policy)
        for dec in decisions:
            self.assertEqual(dec.clearance, CLEARANCE_QUARANTINED)
            self.assertTrue(dec.spike_detected)
            self.assertEqual(weights[dec.canonical_key], 0.0)

    def test_student_gust_ceiling_triggers_hold_wind(self) -> None:
        policy = GustEnvelopePolicy(student_max_gust_kt=14.0)
        vec = _vectors_from([_rec("STU-HOLD", sku="NAV-260", tier="STUDENT", jumps=8, wt=190.0, area=260.0, wind=12.0, gust=17.0)])[0]
        dec = evaluate_vector_fence(vec, policy)
        self.assertEqual(dec.clearance, CLEARANCE_HOLD_WIND)
        self.assertEqual(dec.effective_weight, 0.1)

    def test_moderate_wind_shear_smoothly_downweighted(self) -> None:
        policy = GustEnvelopePolicy(severe_shear_kt_per_kft=16.0)
        vec = _vectors_from([_rec("SHEAR-MOD", wind=10.0, gust=15.0, shear=22.0)])[0]
        dec = evaluate_vector_fence(vec, policy)
        self.assertEqual(dec.clearance, CLEARANCE_DOWNWEIGHTED)
        self.assertGreater(dec.effective_weight, 0.1)
        self.assertLess(dec.effective_weight, 0.8)

    def test_corrupted_shard_quarantines_sibling_normal_slots(self) -> None:
        policy = GustEnvelopePolicy(shard_quarantine_ratio=0.60)
        records = [
            _rec("BAD-1", "SHARD-BAD", 1, wind=6.0, gust=45.0),
            _rec("BAD-2", "SHARD-BAD", 2, sku="SIL-190", tier="LICENSE_A", wind=6.0, gust=42.0),
            _rec("SIBLING-CLEAN", "SHARD-BAD", 3, sku="NAV-260", tier="STUDENT", jumps=10, wt=185.0, area=260.0, wind=7.0, gust=10.0),
        ]
        decisions, weights, summary = evaluate_batch_fence(_vectors_from(records), policy)
        self.assertIn("SHARD-BAD", summary.quarantined_shards)
        sibling = next(d for d in decisions if d.sortie_id == "SIBLING-CLEAN")
        self.assertEqual(sibling.clearance, CLEARANCE_QUARANTINED)
        self.assertEqual(weights[sibling.canonical_key], 0.0)

    def test_load_default_envelope_policy_from_config(self) -> None:
        policy = load_envelope_policy()
        self.assertEqual(policy.rule_gen, "dz-safety-2026-r1")
        self.assertEqual(policy.max_gust_for_tier("STUDENT"), 14.0)
        self.assertEqual(policy.max_gust_for_tier("PRO_SWOOP"), 28.0)


if __name__ == "__main__":
    unittest.main()
