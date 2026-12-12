"""End-to-end dropzone canopy selection orchestration pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from canopy_wing_sel.chute_fold.service import fold_microbatch_sequence
from canopy_wing_sel.dropzone_feed.contracts import CanopySortieRecord, DropzoneWindowSpec
from canopy_wing_sel.dropzone_feed.service import ingest_dropzone_batch, parse_sortie_record
from canopy_wing_sel.gust_fence.contracts import GustEnvelopePolicy
from canopy_wing_sel.gust_fence.service import evaluate_batch_fence, load_envelope_policy
from canopy_wing_sel.rigging_store.service import RiggingLedgerStore
from canopy_wing_sel.wind_rescale.service import fit_wind_profile, rescale_slot_batch
from canopy_wing_sel.wing_ranker.service import CanopyRankerEngine, load_canopy_catalog


def _compute_batch_digest(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


class DropzoneSelectionPipeline:
    """Stateful dropzone canopy ranking pipeline backed by SQLite WAL rigging ledger."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._store = RiggingLedgerStore(db_path=db_path)
        self._base_policy = load_envelope_policy()
        self._catalog = load_canopy_catalog()
        ckpt = self._store.get_latest_checkpoint()
        self._ranker = CanopyRankerEngine(rule_gen=ckpt.rule_gen, catalog=self._catalog)
        self._ranker.load_snapshot(ckpt.rule_gen, ckpt.weights, ckpt.bias, ckpt.step_count)

    @property
    def store(self) -> RiggingLedgerStore:
        return self._store

    @property
    def ranker(self) -> CanopyRankerEngine:
        return self._ranker

    def close(self) -> None:
        self._store.close()

    def _current_policy(self) -> GustEnvelopePolicy:
        rule = self._store.get_active_rule()
        return GustEnvelopePolicy(
            rule.rule_gen, rule.student_max_gust_kt, rule.licensed_max_gust_kt, rule.pro_swoop_max_gust_kt,
            self._base_policy.anemometer_spike_delta_kt, self._base_policy.severe_shear_kt_per_kft,
            self._base_policy.pro_swoop_min_jumps, self._base_policy.pro_swoop_min_wl_psf,
            self._base_policy.pro_swoop_max_wl_psf, self._base_policy.pro_swoop_min_area_sqft,
        )

    def health_payload(self) -> dict[str, Any]:
        rule, ckpt = self._store.get_active_rule(), self._store.get_latest_checkpoint()
        return {
            "status": "ok", "service": "canopy_wing_sel", "active_rule_gen": rule.rule_gen,
            "rule_lock_version": rule.lock_version, "checkpoint_version": ckpt.lock_version,
        }

    def get_rigging_status(self) -> dict[str, Any]:
        return {
            "overview": self._store.get_overview().to_dict(),
            "safety_rules": [r.to_dict() for r in self._store.list_safety_rules()],
            "ranker_snapshot": self._ranker.snapshot().to_dict(),
        }

    def upgrade_safety_rule(
        self, rule_gen: str, student_max_gust_kt: float, licensed_max_gust_kt: float,
        pro_swoop_max_gust_kt: float, expected_version: int,
    ) -> dict[str, Any]:
        updated = self._store.register_or_upgrade_rule(
            rule_gen, student_max_gust_kt, licensed_max_gust_kt, pro_swoop_max_gust_kt, expected_version,
        )
        audit = self._ranker.switch_rule_generation(updated.rule_gen)
        ckpt, snap = self._store.get_latest_checkpoint(), self._ranker.snapshot()
        saved = self._store.save_checkpoint(
            snap.rule_gen, snap.weights, snap.bias, snap.step_count, ckpt.lock_version, f"rule_upgrade:{updated.rule_gen}"
        )
        return {"active_rule": updated.to_dict(), "gradient_reset_audit": audit.to_dict(), "checkpoint": saved.to_dict()}

    def retract_shard(self, shard_id: str, reason: str = "late_retraction") -> dict[str, Any]:
        result = self._store.retract_airspace_shard(shard_id, reason=reason)
        latest = self._store.get_latest_checkpoint()
        self._ranker.load_snapshot(latest.rule_gen, latest.weights, latest.bias, latest.step_count)
        return {"retraction": result.to_dict(), "active_checkpoint": latest.to_dict()}

    def rank_batch(
        self, records: Sequence[Mapping[str, Any] | CanopySortieRecord], batch_id: str,
        window_start_sec: int | None = None, window_end_sec: int | None = None,
        rule_gen: str | None = None, microbatch_size: int = 8, apply_training_step: bool = False,
    ) -> dict[str, Any]:
        """Process a dropzone canopy batch idempotently through all runtime subpackages."""
        parsed = [parse_sortie_record(item) for item in records]
        policy = self._current_policy()
        target_gen = rule_gen or policy.rule_gen
        digest = _compute_batch_digest({
            "batch_id": batch_id, "rule_gen": target_gen, "ws": window_start_sec, "we": window_end_sec,
            "mb": microbatch_size, "train": apply_training_step,
            "rows": [
                (r.sortie_id, r.dropzone_code, r.shard_id, r.slot_seq, r.timestamp_sec,
                 r.canopy_sku, r.exit_weight_lb, r.canopy_area_sqft, r.surface_gust_kt, r.is_padding)
                for r in parsed
            ],
        })
        existing = self._store.lookup_receipt(batch_id)
        if existing is not None and existing.payload_digest == digest:
            cached = json.loads(existing.response_json)
            cached["idempotent_replay"] = True
            return cached

        window = (
            DropzoneWindowSpec(window_start_sec, window_end_sec)
            if (window_start_sec is not None and window_end_sec is not None)
            else DropzoneWindowSpec(0, 1, allow_unbounded=True)
        )
        if target_gen != self._ranker.active_rule_gen:
            self._ranker.switch_rule_generation(target_gen)

        plan = ingest_dropzone_batch(parsed, window=window, microbatch_size=microbatch_size)
        prof_rev = f"profile-{target_gen}"
        profile = fit_wind_profile(plan.slots, profile_rev=prof_rev)
        vectors = rescale_slot_batch(plan.slots, profile, expected_rev=prof_rev)
        decisions, f_weights, f_summary = evaluate_batch_fence(vectors, policy)

        vec_by_key = {vec.canonical_key: vec for vec in vectors}
        mb_vecs = [[vec_by_key[s.canonical_key] for s in mb.slots] for mb in plan.microbatches]
        aggregate = fold_microbatch_sequence(mb_vecs, sample_weights=f_weights)

        pre_ckpt = self._store.get_latest_checkpoint()
        post_ckpt, step_audit_dict = pre_ckpt, None
        if apply_training_step:
            for chunk in mb_vecs:
                self._ranker.accumulate_microbatch(chunk, fence_weights=f_weights, rule_gen=target_gen)
            step_audit_dict = self._ranker.commit_accumulated_step().to_dict()
            snap = self._ranker.snapshot()
            post_ckpt = self._store.save_checkpoint(
                snap.rule_gen, snap.weights, snap.bias, snap.step_count, pre_ckpt.lock_version, f"batch:{batch_id}"
            )

        ranked = self._ranker.rank_candidates(vectors, decisions, aggregate=aggregate)
        payload: dict[str, Any] = {
            "batch_id": batch_id, "idempotent_replay": False, "rule_gen": target_gen,
            "intake": plan.to_summary_dict(), "profile_rev": profile.profile_rev,
            "aggregate": aggregate.to_dict(), "fence_summary": f_summary.to_dict(),
            "ranked_candidates": [c.to_dict() for c in ranked],
            "training_step_audit": step_audit_dict,
            "checkpoint_version": post_ckpt.lock_version, "checkpoint_id": post_ckpt.checkpoint_id,
        }
        committed, _ = self._store.commit_batch_receipt(
            batch_id, digest, target_gen, payload, aggregate.source_shards,
            pre_ckpt.checkpoint_id, post_ckpt.checkpoint_id,
        )
        return committed
