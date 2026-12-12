"""End-to-end dropzone canopy selection orchestration pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from canopy_wing_sel.chute_fold.service import fold_microbatch_sequence
from canopy_wing_sel.dropzone_feed.contracts import CanopySortieRecord, DropzoneWindowSpec
from canopy_wing_sel.dropzone_feed.service import build_canonical_key, ingest_dropzone_batch, parse_sortie_record
from canopy_wing_sel.gust_fence.contracts import GustEnvelopePolicy
from canopy_wing_sel.gust_fence.service import evaluate_batch_fence, load_envelope_policy
from canopy_wing_sel.rigging_store.contracts import BatchReceiptRecord, SafetyRuleRow, StaleBatchPayloadConflict
from canopy_wing_sel.rigging_store.service import RiggingLedgerStore
from canopy_wing_sel.wind_rescale.service import fit_wind_profile, rescale_slot_batch
from canopy_wing_sel.wing_ranker.service import CanopyRankerEngine, load_canopy_catalog

# Every persisted record field that can influence intake, scaling, fencing, or ranking.
# A change to ANY of these (e.g. sensor_fault / jumper_tier / jump_count) must change the
# digest so a retry can never silently replay a stale clearance receipt.
_DIGEST_RECORD_FIELDS: tuple[str, ...] = (
    "sortie_id", "dropzone_code", "shard_id", "slot_seq", "timestamp_sec", "canopy_sku",
    "jumper_tier", "jump_count", "exit_weight_lb", "canopy_area_sqft", "aspect_ratio",
    "surface_wind_kt", "surface_gust_kt", "aloft_shear_kt", "is_padding", "sensor_fault",
    "target_preference",
)


def _canonical_record_tuple(record: CanopySortieRecord) -> tuple[Any, ...]:
    """Project a parsed record onto every decision-relevant field, order-independent of arrival."""
    return tuple(getattr(record, field) for field in _DIGEST_RECORD_FIELDS)


def _compute_batch_digest(payload: Mapping[str, Any]) -> str:
    """Stable SHA-256 over batch parameters plus the canonicalized, order-independent record set."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def _build_batch_digest(
    parsed: Sequence[CanopySortieRecord], batch_id: str, target_gen: str,
    window_start_sec: int | None, window_end_sec: int | None,
    microbatch_size: int, apply_training_step: bool,
) -> str:
    """Digest all decision-relevant inputs; arrival order is normalized away via canonical sorting."""
    canonical_rows = [
        _canonical_record_tuple(record)
        for record in sorted(parsed, key=build_canonical_key)
    ]
    return _compute_batch_digest({
        "batch_id": batch_id, "rule_gen": target_gen, "ws": window_start_sec, "we": window_end_sec,
        "mb": microbatch_size, "train": apply_training_step, "rows": canonical_rows,
    })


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
        return self._policy_from_rule(self._store.get_active_rule())

    def health_payload(self) -> dict[str, Any]:
        rule, ckpt = self._store.get_active_rule(), self._store.get_latest_checkpoint()
        return {
            "status": "ok", "service": "canopy_wing_sel", "active_rule_gen": rule.rule_gen,
            "rule_lock_version": rule.lock_version, "checkpoint_version": ckpt.lock_version,
        }

    def _annotate_receipt_applicability(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Judge whether a (possibly historical) receipt is still the current release conclusion.

        A stored receipt remains authoritative only while its rule_gen matches the currently
        active safety rule generation. After a concurrent rule change the old leaderboard is
        retained for audit but must never be presented as the live conclusion.
        """
        active = self._store.get_active_rule()
        receipt_gen = str(payload.get("rule_gen", ""))
        current_top = next(
            (c for c in payload.get("ranked_candidates", []) if int(c.get("rank", 0)) == 1), None,
        )
        payload["receipt_rule_gen"] = receipt_gen
        payload["active_rule_gen"] = active.rule_gen
        payload["active_rule_lock_version"] = active.lock_version
        payload["receipt_current"] = receipt_gen == active.rule_gen
        payload["usable_as_current_release"] = receipt_gen == active.rule_gen
        payload["current_top_sku"] = current_top.get("canopy_sku") if current_top else None
        return payload

    def get_rigging_status(self) -> dict[str, Any]:
        return {
            "overview": self._store.get_overview().to_dict(),
            "safety_rules": [r.to_dict() for r in self._store.list_safety_rules()],
            "ranker_snapshot": self._ranker.snapshot().to_dict(),
        }

    @staticmethod
    def _leaderboard_index(response_payload: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """Map SKU -> {rank, score} from a stored rank response for deterministic diffing."""
        return {
            str(candidate["canopy_sku"]): {
                "rank": int(candidate["rank"]),
                "score": float(candidate["score"]),
                "clearance_status": str(candidate.get("clearance_status", "")),
            }
            for candidate in response_payload.get("ranked_candidates", [])
        }

    def _diff_leaderboards(
        self, baseline: Mapping[str, Any], comparison: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Explain rank/score/top-pick differences between two stored rule-era leaderboards."""
        base_idx, other_idx = self._leaderboard_index(baseline), self._leaderboard_index(comparison)
        base_top = next((sku for sku, v in base_idx.items() if v["rank"] == 1), None)
        other_top = next((sku for sku, v in other_idx.items() if v["rank"] == 1), None)
        all_skus = sorted(set(base_idx) | set(other_idx))
        changes = []
        for sku in all_skus:
            before, after = base_idx.get(sku), other_idx.get(sku)
            if before is None or after is None:
                changes.append({"canopy_sku": sku, "present_before": before is not None,
                                "present_after": after is not None, "rank_delta": None, "score_delta": None})
                continue
            changes.append({
                "canopy_sku": sku, "present_before": True, "present_after": True,
                "rank_before": before["rank"], "rank_after": after["rank"],
                "rank_delta": after["rank"] - before["rank"],
                "score_before": before["score"], "score_after": after["score"],
                "score_delta": round(after["score"] - before["score"], 10),
                "clearance_before": before["clearance_status"],
                "clearance_after": after["clearance_status"],
            })
        reordered = any(
            item.get("rank_delta") not in (None, 0) for item in changes
        ) or base_top != other_top
        return {
            "baseline_rule_gen": baseline.get("rule_gen"),
            "comparison_rule_gen": comparison.get("rule_gen"),
            "baseline_top_sku": base_top,
            "comparison_top_sku": other_top,
            "top_pick_changed": base_top != other_top,
            "rank_order_changed": reordered,
            "candidate_deltas": changes,
        }

    def audit_receipt(self, batch_id: str, compare_rule_gen: str | None = None) -> dict[str, Any]:
        """Return a stored receipt with current applicability and an explicit two-leaderboard diff.

        The historical leaderboard stays available for audit even after a rule change; the
        response states which generation is live and why the old receipt is or is not usable.
        """
        record = self._store.lookup_receipt(batch_id)
        if record is None:
            raise KeyError(f"No committed receipt found for batch_id '{batch_id}'")
        active = self._store.get_active_rule()
        stored = json.loads(record.response_json)
        audit = {
            "batch_id": record.batch_id,
            "payload_digest": record.payload_digest,
            "receipt_rule_gen": record.rule_gen,
            "receipt_checkpoint_id": record.checkpoint_id,
            "committed_at": record.committed_at,
            "active_rule_gen": active.rule_gen,
            "active_rule_lock_version": active.lock_version,
            "usable_as_current_release": record.rule_gen == active.rule_gen,
            "stored_leaderboard": stored.get("ranked_candidates", []),
        }

        comparison_payload: dict[str, Any] | None = None
        if compare_rule_gen is not None:
            comparison_payload = self._find_receipt_payload(batch_id=None, rule_gen=compare_rule_gen)
        elif record.rule_gen != active.rule_gen:
            # Default: explain why the first choice moved relative to the live generation.
            comparison_payload = self._recompute_under_active_rule(record)
        if comparison_payload is not None:
            audit["leaderboard_diff"] = self._diff_leaderboards(stored, comparison_payload)
        else:
            audit["leaderboard_diff"] = None
        return audit

    def _find_receipt_payload(self, batch_id: str | None, rule_gen: str) -> dict[str, Any] | None:
        for receipt in self._store.list_receipts():
            if receipt.rule_gen == rule_gen and (batch_id is None or receipt.batch_id == batch_id):
                return json.loads(receipt.response_json)
        return None

    def _evaluate_inputs(
        self,
        parsed: Sequence[CanopySortieRecord],
        policy: GustEnvelopePolicy,
        target_gen: str,
        window: DropzoneWindowSpec,
        microbatch_size: int,
        engine: CanopyRankerEngine,
    ) -> dict[str, Any]:
        """Pure, side-effect-free evaluation: no ranker mutation, no checkpoint, no ledger write."""
        plan = ingest_dropzone_batch(parsed, window=window, microbatch_size=microbatch_size)
        prof_rev = f"profile-{target_gen}"
        profile = fit_wind_profile(plan.slots, profile_rev=prof_rev)
        vectors = rescale_slot_batch(plan.slots, profile, expected_rev=prof_rev)
        decisions, f_weights, f_summary = evaluate_batch_fence(vectors, policy)

        vec_by_key = {vec.canonical_key: vec for vec in vectors}
        mb_vecs = [[vec_by_key[s.canonical_key] for s in mb.slots] for mb in plan.microbatches]
        aggregate = fold_microbatch_sequence(mb_vecs, sample_weights=f_weights)
        ranked = engine.rank_candidates(vectors, decisions, aggregate=aggregate)
        return {
            "plan": plan, "profile": profile, "vectors": vectors, "decisions": decisions,
            "fence_weights": f_weights, "fence_summary": f_summary, "aggregate": aggregate,
            "ranked": ranked,
        }

    def _recompute_under_active_rule(self, record: BatchReceiptRecord) -> dict[str, Any] | None:
        """Re-rank the audited batch's saved inputs under the live rule, read-only and un-accounted."""
        snapshot = json.loads(record.canonical_input_json)
        raw_rows = snapshot.get("records")
        if not raw_rows:
            return None
        active = self._store.get_active_rule()
        policy = self._policy_from_rule(active)
        parsed = [parse_sortie_record(row) for row in raw_rows]
        window = DropzoneWindowSpec(
            int(snapshot["window_start_sec"]), int(snapshot["window_end_sec"])
        ) if snapshot.get("window_start_sec") is not None and snapshot.get("window_end_sec") is not None \
            else DropzoneWindowSpec(0, 1, allow_unbounded=True)
        # A throwaway engine seeded from the live checkpoint: never mutates committed ranker state.
        ckpt = self._store.get_latest_checkpoint()
        engine = CanopyRankerEngine(rule_gen=active.rule_gen, catalog=self._catalog)
        engine.load_snapshot(active.rule_gen, ckpt.weights, ckpt.bias, ckpt.step_count)
        evaluated = self._evaluate_inputs(
            parsed, policy, active.rule_gen, window, int(snapshot.get("microbatch_size", 8)), engine,
        )
        return {
            "batch_id": record.batch_id, "rule_gen": active.rule_gen,
            "ranked_candidates": [c.to_dict() for c in evaluated["ranked"]],
        }

    def _policy_from_rule(self, rule: SafetyRuleRow) -> GustEnvelopePolicy:
        return GustEnvelopePolicy(
            rule.rule_gen, rule.student_max_gust_kt, rule.licensed_max_gust_kt, rule.pro_swoop_max_gust_kt,
            self._base_policy.anemometer_spike_delta_kt, self._base_policy.severe_shear_kt_per_kft,
            self._base_policy.pro_swoop_min_jumps, self._base_policy.pro_swoop_min_wl_psf,
            self._base_policy.pro_swoop_max_wl_psf, self._base_policy.pro_swoop_min_area_sqft,
        )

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
        digest = _build_batch_digest(
            parsed, batch_id, target_gen, window_start_sec, window_end_sec,
            microbatch_size, apply_training_step,
        )
        existing = self._store.lookup_receipt(batch_id)
        if existing is not None:
            if existing.payload_digest != digest:
                # Same batch_id but a decision-relevant input changed (e.g. sensor_fault flag or
                # jumper qualification): refuse to re-account rather than replaying the old verdict.
                raise StaleBatchPayloadConflict(batch_id, existing.payload_digest, digest)
            cached = json.loads(existing.response_json)
            cached["idempotent_replay"] = True
            return self._annotate_receipt_applicability(cached)

        window = (
            DropzoneWindowSpec(window_start_sec, window_end_sec)
            if (window_start_sec is not None and window_end_sec is not None)
            else DropzoneWindowSpec(0, 1, allow_unbounded=True)
        )
        if target_gen != self._ranker.active_rule_gen:
            self._ranker.switch_rule_generation(target_gen)

        evaluated = self._evaluate_inputs(parsed, policy, target_gen, window, microbatch_size, self._ranker)
        plan, profile = evaluated["plan"], evaluated["profile"]
        f_weights, f_summary = evaluated["fence_weights"], evaluated["fence_summary"]
        aggregate, ranked = evaluated["aggregate"], evaluated["ranked"]
        vec_by_key = {vec.canonical_key: vec for vec in evaluated["vectors"]}
        mb_vecs = [[vec_by_key[s.canonical_key] for s in mb.slots] for mb in plan.microbatches]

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
            # Re-rank against post-step weights so the receipt reflects the committed checkpoint.
            ranked = self._ranker.rank_candidates(evaluated["vectors"], evaluated["decisions"], aggregate=aggregate)

        canonical_input = {
            "records": [dict(zip(_DIGEST_RECORD_FIELDS, _canonical_record_tuple(r))) for r in
                        sorted(parsed, key=build_canonical_key)],
            "window_start_sec": window_start_sec,
            "window_end_sec": window_end_sec,
            "microbatch_size": microbatch_size,
        }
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
            pre_ckpt.checkpoint_id, post_ckpt.checkpoint_id, canonical_input=canonical_input,
        )
        return self._annotate_receipt_applicability(committed)
