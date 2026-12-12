"""SQLite WAL rigging ledger with idempotency, optimistic locks, and shard rollback."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Mapping, Sequence, Tuple

from canopy_wing_sel.gust_fence.contracts import GustEnvelopePolicy
from canopy_wing_sel.wing_ranker.contracts import RankerHyperParams

from .contracts import (
    BatchReceiptRecord, CheckpointRow, OptimisticLockConflict,
    RetractionResult, SafetyRuleRow, StaleBatchPayloadConflict, StoreOverview,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS safety_rules ("
    "rule_gen TEXT PRIMARY KEY, student_max_gust_kt REAL NOT NULL, "
    "licensed_max_gust_kt REAL NOT NULL, pro_swoop_max_gust_kt REAL NOT NULL, "
    "lock_version INTEGER NOT NULL, is_active INTEGER NOT NULL, updated_at INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS ranker_checkpoints ("
    "checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_gen TEXT NOT NULL, "
    "weights_json TEXT NOT NULL, bias REAL NOT NULL, step_count INTEGER NOT NULL, "
    "lock_version INTEGER NOT NULL UNIQUE, source_tag TEXT NOT NULL, created_at INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_receipts ("
    "batch_id TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, rule_gen TEXT NOT NULL, "
    "checkpoint_id INTEGER NOT NULL, response_json TEXT NOT NULL, committed_at INTEGER NOT NULL, "
    "canonical_input_json TEXT NOT NULL DEFAULT '{}');"
    "CREATE TABLE IF NOT EXISTS shard_ledger ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, shard_id TEXT NOT NULL, batch_id TEXT NOT NULL, "
    "status TEXT NOT NULL, pre_checkpoint_id INTEGER NOT NULL, post_checkpoint_id INTEGER NOT NULL, "
    "retract_reason TEXT NOT NULL DEFAULT '', updated_at INTEGER NOT NULL, UNIQUE(shard_id, batch_id));"
)


class RiggingLedgerStore:
    """Thread-safe SQLite WAL store for dropzone safety rules, checkpoints, and receipts."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._configure_pragmas()
        self._init_schema_and_seed()

    def _configure_pragmas(self) -> str:
        cur = self._conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON")
        if self._db_path != ":memory:":
            mode = cur.execute("PRAGMA journal_mode = WAL").fetchone()[0]
            cur.execute("PRAGMA synchronous = NORMAL")
            return str(mode).lower()
        return str(cur.execute("PRAGMA journal_mode").fetchone()[0]).lower()

    def _init_schema_and_seed(self) -> None:
        now, policy, defaults = int(time.time()), GustEnvelopePolicy(), RankerHyperParams()
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA_SQL)
            self._migrate_legacy_schema()
            if self._conn.execute("SELECT COUNT(*) FROM safety_rules").fetchone()[0] == 0:
                self._conn.execute(
                    "INSERT INTO safety_rules VALUES (?, ?, ?, ?, 1, 1, ?)",
                    (policy.rule_gen, policy.student_max_gust_kt, policy.licensed_max_gust_kt, policy.pro_swoop_max_gust_kt, now),
                )
            if self._conn.execute("SELECT COUNT(*) FROM ranker_checkpoints").fetchone()[0] == 0:
                self._conn.execute(
                    "INSERT INTO ranker_checkpoints (rule_gen, weights_json, bias, step_count, lock_version, source_tag, created_at) "
                    "VALUES (?, ?, ?, 0, 1, 'bootstrap', ?)",
                    (policy.rule_gen, json.dumps(list(defaults.default_weights)), defaults.default_bias, now),
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _migrate_legacy_schema(self) -> None:
        """Add columns introduced after the initial snapshot to pre-existing ledger files."""
        receipt_cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(batch_receipts)")}
        if "canonical_input_json" not in receipt_cols:
            self._conn.execute(
                "ALTER TABLE batch_receipts ADD COLUMN canonical_input_json TEXT NOT NULL DEFAULT '{}'"
            )

    def get_active_rule(self) -> SafetyRuleRow:
        with self._lock:
            row = self._conn.execute("SELECT * FROM safety_rules WHERE is_active = 1 ORDER BY lock_version DESC LIMIT 1").fetchone()
            if row is None:
                raise RuntimeError("No active safety rule found in rigging ledger")
            return self._row_to_rule(row)

    def list_safety_rules(self) -> Tuple[SafetyRuleRow, ...]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM safety_rules ORDER BY lock_version ASC, rule_gen ASC").fetchall()
            return tuple(self._row_to_rule(r) for r in rows)

    def register_or_upgrade_rule(
        self, rule_gen: str, student_max_gust_kt: float, licensed_max_gust_kt: float,
        pro_swoop_max_gust_kt: float, expected_version: int,
    ) -> SafetyRuleRow:
        """Promote a safety rule generation guarded by optimistic lock_version check."""
        now = int(time.time())
        with self._lock, self._conn:
            active = self.get_active_rule()
            if active.lock_version != expected_version:
                raise OptimisticLockConflict(f"Safety rule lock conflict: expected {expected_version}, current {active.lock_version}")
            next_ver = active.lock_version + 1
            cur = self._conn.execute(
                "UPDATE safety_rules SET is_active = 0 WHERE rule_gen = ? AND lock_version = ?",
                (active.rule_gen, expected_version),
            )
            if cur.rowcount != 1:
                raise OptimisticLockConflict(f"Concurrent rule modification detected for version {expected_version}")
            exists = self._conn.execute("SELECT 1 FROM safety_rules WHERE rule_gen = ?", (rule_gen,)).fetchone()
            if exists is not None:
                self._conn.execute(
                    "UPDATE safety_rules SET student_max_gust_kt=?, licensed_max_gust_kt=?, pro_swoop_max_gust_kt=?, "
                    "lock_version=?, is_active=1, updated_at=? WHERE rule_gen=?",
                    (float(student_max_gust_kt), float(licensed_max_gust_kt), float(pro_swoop_max_gust_kt), next_ver, now, rule_gen),
                )
            else:
                self._conn.execute(
                    "INSERT INTO safety_rules VALUES (?, ?, ?, ?, ?, 1, ?)",
                    (rule_gen, float(student_max_gust_kt), float(licensed_max_gust_kt), float(pro_swoop_max_gust_kt), next_ver, now),
                )
            return self.get_active_rule()

    def get_latest_checkpoint(self) -> CheckpointRow:
        with self._lock:
            row = self._conn.execute("SELECT * FROM ranker_checkpoints ORDER BY lock_version DESC LIMIT 1").fetchone()
            if row is None:
                raise RuntimeError("No checkpoint found in rigging ledger")
            return self._row_to_checkpoint(row)

    def get_checkpoint_by_id(self, checkpoint_id: int) -> CheckpointRow | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM ranker_checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
            return self._row_to_checkpoint(row) if row is not None else None

    def save_checkpoint(
        self, rule_gen: str, weights: Sequence[float], bias: float,
        step_count: int, expected_version: int, source_tag: str = "step",
    ) -> CheckpointRow:
        """Persist a new ranker checkpoint enforcing optimistic lock_version check."""
        now = int(time.time())
        with self._lock, self._conn:
            latest = self.get_latest_checkpoint()
            if latest.lock_version != expected_version:
                raise OptimisticLockConflict(f"Checkpoint lock conflict: expected {expected_version}, current {latest.lock_version}")
            next_ver = latest.lock_version + 1
            try:
                cur = self._conn.execute(
                    "INSERT INTO ranker_checkpoints (rule_gen, weights_json, bias, step_count, lock_version, source_tag, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (rule_gen, json.dumps([float(w) for w in weights]), float(bias), int(step_count), next_ver, source_tag, now),
                )
            except sqlite3.IntegrityError as exc:
                raise OptimisticLockConflict(f"Checkpoint version {next_ver} written concurrently") from exc
            row = self._conn.execute("SELECT * FROM ranker_checkpoints WHERE checkpoint_id = ?", (cur.lastrowid,)).fetchone()
            return self._row_to_checkpoint(row)

    def lookup_receipt(self, batch_id: str) -> BatchReceiptRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
            if row is None:
                return None
            return self._row_to_receipt(row)

    def list_receipts(self) -> Tuple[BatchReceiptRecord, ...]:
        """Return every committed receipt (including superseded rule-era leaderboards) for audit."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM batch_receipts ORDER BY committed_at ASC, batch_id ASC"
            ).fetchall()
            return tuple(self._row_to_receipt(row) for row in rows)

    @staticmethod
    def _row_to_receipt(row: sqlite3.Row) -> BatchReceiptRecord:
        keys = row.keys()
        return BatchReceiptRecord(
            str(row["batch_id"]), str(row["payload_digest"]), str(row["rule_gen"]),
            int(row["checkpoint_id"]), str(row["response_json"]), int(row["committed_at"]),
            str(row["canonical_input_json"]) if "canonical_input_json" in keys else "{}",
        )

    def commit_batch_receipt(
        self, batch_id: str, payload_digest: str, rule_gen: str, response_payload: Mapping[str, Any],
        shard_ids: Sequence[str], pre_checkpoint_id: int, post_checkpoint_id: int,
        canonical_input: Mapping[str, Any] | None = None,
    ) -> Tuple[dict[str, Any], bool]:
        """Atomically store idempotent batch receipt and shard ledger rows."""
        now = int(time.time())
        canonical_json = json.dumps(canonical_input or {}, sort_keys=True, ensure_ascii=False, default=str)
        with self._lock, self._conn:
            existing = self.lookup_receipt(batch_id)
            if existing is not None:
                if existing.payload_digest != payload_digest:
                    raise StaleBatchPayloadConflict(batch_id, existing.payload_digest, payload_digest)
                cached = json.loads(existing.response_json)
                cached["idempotent_replay"] = True
                return cached, True
            serialized = json.dumps(response_payload, ensure_ascii=False, sort_keys=True)
            self._conn.execute(
                "INSERT INTO batch_receipts "
                "(batch_id, payload_digest, rule_gen, checkpoint_id, response_json, committed_at, canonical_input_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (batch_id, payload_digest, rule_gen, post_checkpoint_id, serialized, now, canonical_json),
            )
            for shard_id in sorted(set(shard_ids)):
                self._conn.execute(
                    "INSERT OR IGNORE INTO shard_ledger (shard_id, batch_id, status, pre_checkpoint_id, post_checkpoint_id, retract_reason, updated_at) "
                    "VALUES (?, ?, 'ACTIVE', ?, ?, '', ?)",
                    (shard_id, batch_id, pre_checkpoint_id, post_checkpoint_id, now),
                )
            fresh = dict(response_payload)
            fresh["idempotent_replay"] = False
            return fresh, False

    def retract_airspace_shard(self, shard_id: str, reason: str = "late_retraction") -> RetractionResult:
        """Retract a late/anomalous airspace shard and restore pre-shard checkpoint snapshot."""
        now = int(time.time())
        with self._lock, self._conn:
            active_rows = self._conn.execute(
                "SELECT * FROM shard_ledger WHERE shard_id = ? AND status = 'ACTIVE' ORDER BY id ASC", (shard_id,)
            ).fetchall()
            latest = self.get_latest_checkpoint()
            if not active_rows:
                prior = self._conn.execute(
                    "SELECT COUNT(*) FROM shard_ledger WHERE shard_id = ? AND status = 'RETRACTED'", (shard_id,)
                ).fetchone()[0]
                return RetractionResult(shard_id, prior > 0, 0, None, latest.lock_version, reason)

            target_id = int(active_rows[0]["pre_checkpoint_id"])
            self._conn.execute(
                "UPDATE shard_ledger SET status='RETRACTED', retract_reason=?, updated_at=? WHERE shard_id=? AND status='ACTIVE'",
                (reason, now, shard_id),
            )
            target_ckpt = self.get_checkpoint_by_id(target_id)
            if target_ckpt is None:
                return RetractionResult(shard_id, False, len(active_rows), None, latest.lock_version, reason)
            restored = self.save_checkpoint(
                target_ckpt.rule_gen, target_ckpt.weights, target_ckpt.bias,
                target_ckpt.step_count, latest.lock_version, f"rollback:{shard_id}",
            )
            return RetractionResult(shard_id, False, len(active_rows), target_ckpt.checkpoint_id, restored.lock_version, reason)

    def get_overview(self) -> StoreOverview:
        with self._lock:
            receipts_cnt = int(self._conn.execute("SELECT COUNT(*) FROM batch_receipts").fetchone()[0])
            active = tuple(str(r["shard_id"]) for r in self._conn.execute(
                "SELECT DISTINCT shard_id FROM shard_ledger WHERE status='ACTIVE' ORDER BY shard_id ASC"
            ).fetchall())
            retracted = tuple(str(r["shard_id"]) for r in self._conn.execute(
                "SELECT DISTINCT shard_id FROM shard_ledger WHERE status='RETRACTED' ORDER BY shard_id ASC"
            ).fetchall())
            return StoreOverview(
                self._db_path, self._journal_mode, self.get_active_rule(),
                self.get_latest_checkpoint(), receipts_cnt, active, retracted,
            )

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> SafetyRuleRow:
        return SafetyRuleRow(
            str(row["rule_gen"]), float(row["student_max_gust_kt"]), float(row["licensed_max_gust_kt"]),
            float(row["pro_swoop_max_gust_kt"]), int(row["lock_version"]), bool(row["is_active"]), int(row["updated_at"]),
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> CheckpointRow:
        w = json.loads(str(row["weights_json"]))
        return CheckpointRow(
            int(row["checkpoint_id"]), str(row["rule_gen"]),
            (float(w[0]), float(w[1]), float(w[2]), float(w[3])), float(row["bias"]),
            int(row["step_count"]), int(row["lock_version"]), str(row["source_tag"]), int(row["created_at"]),
        )
