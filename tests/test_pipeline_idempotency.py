"""Idempotency, out-of-order replay, and rule-era audit tests for the selection pipeline."""

from __future__ import annotations

import copy
import unittest

from canopy_wing_sel.flare_replay.service import BASE_WINDOW_END, BASE_WINDOW_START
from canopy_wing_sel.pipeline import DropzoneSelectionPipeline
from canopy_wing_sel.rigging_store.contracts import StaleBatchPayloadConflict


def _record(sortie_id: str, *, sku: str, tier: str, jumps: int, gust: float, fault: bool = False) -> dict:
    return {
        "sortie_id": sortie_id, "dropzone_code": "DZ-NORTH", "shard_id": "SHARD-T1",
        "slot_seq": int(sortie_id.split("-")[-1]), "timestamp_sec": BASE_WINDOW_START + 20,
        "canopy_sku": sku, "jumper_tier": tier, "jump_count": jumps,
        "exit_weight_lb": 200.0, "canopy_area_sqft": 150.0, "aspect_ratio": 2.48,
        "surface_wind_kt": 8.0, "surface_gust_kt": gust, "aloft_shear_kt": 5.0,
        "is_padding": False, "sensor_fault": fault,
    }


class TestPipelineIdempotency(unittest.TestCase):
    def setUp(self) -> None:
        self.pipe = DropzoneSelectionPipeline(":memory:")
        self.records = [
            _record("S-1", sku="SAB-150", tier="LICENSE_B", jumps=240, gust=12.0),
            _record("S-2", sku="VLX-096", tier="PRO_SWOOP", jumps=920, gust=16.0),
            _record("S-3", sku="NAV-260", tier="STUDENT", jumps=12, gust=10.0),
        ]
        self.kw = dict(
            window_start_sec=BASE_WINDOW_START, window_end_sec=BASE_WINDOW_END, microbatch_size=2,
        )

    def tearDown(self) -> None:
        self.pipe.close()

    def test_sensor_fault_flip_invalidates_old_receipt(self) -> None:
        first = self.pipe.rank_batch(self.records, batch_id="B1", **self.kw)
        self.assertFalse(first["idempotent_replay"])

        changed = copy.deepcopy(self.records)
        changed[0]["sensor_fault"] = True
        with self.assertRaises(StaleBatchPayloadConflict) as ctx:
            self.pipe.rank_batch(changed, batch_id="B1", **self.kw)
        self.assertEqual(ctx.exception.batch_id, "B1")
        self.assertNotEqual(ctx.exception.stored_digest, ctx.exception.incoming_digest)
        # The historical receipt is retained for audit and nothing is re-accounted.
        self.assertEqual(self.pipe.store.get_overview().total_receipts, 1)

    def test_jumper_qualification_change_is_refused(self) -> None:
        self.pipe.rank_batch(self.records, batch_id="B1", **self.kw)
        changed = copy.deepcopy(self.records)
        changed[1]["jumper_tier"] = "LICENSE_D"
        changed[1]["jump_count"] = 300
        with self.assertRaises(StaleBatchPayloadConflict):
            self.pipe.rank_batch(changed, batch_id="B1", **self.kw)
        self.assertEqual(self.pipe.store.get_overview().total_receipts, 1)

    def test_out_of_order_replay_returns_identical_leaderboard(self) -> None:
        first = self.pipe.rank_batch(self.records, batch_id="B1", **self.kw)
        shuffled = [self.records[2], self.records[0], self.records[1]]
        replay = self.pipe.rank_batch(shuffled, batch_id="B1", **self.kw)
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(
            [(c["canopy_sku"], c["score"], c["rank"]) for c in replay["ranked_candidates"]],
            [(c["canopy_sku"], c["score"], c["rank"]) for c in first["ranked_candidates"]],
        )
        self.assertEqual(self.pipe.store.get_overview().total_receipts, 1)

    def test_split_batches_retry_without_double_accounting(self) -> None:
        self.pipe.rank_batch(self.records[:2], batch_id="PART-A", **self.kw)
        self.pipe.rank_batch(self.records[2:], batch_id="PART-B", **self.kw)
        self.assertEqual(self.pipe.store.get_overview().total_receipts, 2)
        again_a = self.pipe.rank_batch(self.records[:2], batch_id="PART-A", **self.kw)
        again_b = self.pipe.rank_batch(self.records[2:], batch_id="PART-B", **self.kw)
        self.assertTrue(again_a["idempotent_replay"])
        self.assertTrue(again_b["idempotent_replay"])
        self.assertEqual(self.pipe.store.get_overview().total_receipts, 2)

    def test_replay_annotated_against_current_rule_generation(self) -> None:
        first = self.pipe.rank_batch(self.records, batch_id="B1", **self.kw)
        self.assertTrue(first["receipt_current"])
        self.assertTrue(first["usable_as_current_release"])
        self.assertEqual(first["receipt_rule_gen"], first["active_rule_gen"])

    def test_rule_change_marks_old_receipt_stale_and_audits_leaderboard_diff(self) -> None:
        first = self.pipe.rank_batch(self.records, batch_id="B1", **self.kw)
        old_top = first["current_top_sku"]
        active = self.pipe.store.get_active_rule()
        self.pipe.upgrade_safety_rule(
            "dz-safety-2026-r2", 9.0, 15.0, 20.0, active.lock_version,
        )

        # Old leaderboard remains readable for audit but is not the current conclusion.
        audit = self.pipe.audit_receipt("B1")
        self.assertFalse(audit["usable_as_current_release"])
        self.assertEqual(audit["receipt_rule_gen"], "dz-safety-2026-r1")
        self.assertEqual(audit["active_rule_gen"], "dz-safety-2026-r2")
        self.assertEqual(audit["stored_leaderboard"][0]["canopy_sku"], old_top)
        diff = audit["leaderboard_diff"]
        self.assertIsNotNone(diff)
        self.assertEqual(diff["baseline_rule_gen"], "dz-safety-2026-r1")
        self.assertEqual(diff["comparison_rule_gen"], "dz-safety-2026-r2")
        self.assertTrue(diff["rank_order_changed"])
        # At least one candidate changed clearance under the tighter rule.
        self.assertTrue(
            any(d.get("clearance_before") != d.get("clearance_after") for d in diff["candidate_deltas"])
        )

        # An explicit same-generation replay still returns the stored historical verdict, flagged stale.
        replay = self.pipe.rank_batch(
            self.records, batch_id="B1", rule_gen="dz-safety-2026-r1", **self.kw,
        )
        self.assertTrue(replay["idempotent_replay"])
        self.assertFalse(replay["usable_as_current_release"])

        # An implicit live-generation retry of the old receipt is refused, not silently re-accounted.
        with self.assertRaises(StaleBatchPayloadConflict):
            self.pipe.rank_batch(self.records, batch_id="B1", **self.kw)
        self.assertEqual(self.pipe.store.get_overview().total_receipts, 1)

    def test_audit_unknown_batch_raises_keyerror(self) -> None:
        with self.assertRaises(KeyError):
            self.pipe.audit_receipt("does-not-exist")


if __name__ == "__main__":
    unittest.main()
