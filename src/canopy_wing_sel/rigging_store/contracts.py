"""Contracts for SQLite WAL dropzone safety rules, receipts, checkpoints, and rollback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Tuple


class OptimisticLockConflict(RuntimeError):
    """Raised when an update supplies a stale lock_version against persisted state."""


class StaleBatchPayloadConflict(OptimisticLockConflict):
    """Raised when a batch_id is retried with a different decision-relevant payload digest.

    The earlier clearance receipt is retained for audit, but the retry must not be re-accounted
    or silently overwrite the prior verdict.
    """

    def __init__(self, batch_id: str, stored_digest: str, incoming_digest: str) -> None:
        super().__init__(
            f"Batch '{batch_id}' was already committed with digest {stored_digest}; "
            f"incoming payload digest {incoming_digest} differs, so the retry is refused"
        )
        self.batch_id = batch_id
        self.stored_digest = stored_digest
        self.incoming_digest = incoming_digest


@dataclass(frozen=True)
class SafetyRuleRow:
    """Persisted dropzone wind safety rule generation protected by optimistic lock."""

    rule_gen: str
    student_max_gust_kt: float
    licensed_max_gust_kt: float
    pro_swoop_max_gust_kt: float
    lock_version: int
    is_active: bool
    updated_at: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointRow:
    """Persisted canopy ranker parameter checkpoint."""

    checkpoint_id: int
    rule_gen: str
    weights: Tuple[float, float, float, float]
    bias: float
    step_count: int
    lock_version: int
    source_tag: str
    created_at: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class BatchReceiptRecord:
    """Idempotent commit receipt for a processed micro-batch request."""

    batch_id: str
    payload_digest: str
    rule_gen: str
    checkpoint_id: int
    response_json: str
    committed_at: int
    canonical_input_json: str = "{}"


@dataclass(frozen=True)
class ShardLedgerEntry:
    """Tracked airspace shard commit supporting late retraction and rollback."""

    shard_id: str
    batch_id: str
    status: str
    pre_checkpoint_id: int
    post_checkpoint_id: int
    retract_reason: str
    updated_at: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetractionResult:
    """Outcome of retracting a late or faulty airspace shard."""

    shard_id: str
    already_retracted: bool
    retracted_entries: int
    restored_from_checkpoint_id: int | None
    new_checkpoint_version: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StoreOverview:
    """Summary of persisted rigging state for API diagnostics."""

    db_path: str
    journal_mode: str
    active_rule: SafetyRuleRow
    latest_checkpoint: CheckpointRow
    total_receipts: int
    active_shards: Tuple[str, ...]
    retracted_shards: Tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "db_path": self.db_path,
            "journal_mode": self.journal_mode,
            "active_rule": self.active_rule.to_dict(),
            "latest_checkpoint": self.latest_checkpoint.to_dict(),
            "total_receipts": self.total_receipts,
            "active_shards": list(self.active_shards),
            "retracted_shards": list(self.retracted_shards),
        }
