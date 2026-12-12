"""Contracts for five-state numerical parity, pre/post reconciliation, and benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Tuple


@dataclass(frozen=True)
class ModeRunDigest:
    """Summary metrics captured for one execution topology (single/micro/full/shuffled/sharded)."""

    mode_name: str
    active_count: int
    ranked_skus: Tuple[str, ...]
    scores_by_sku: Mapping[str, float]
    gust_mean: float
    gust_variance: float
    weights_after_step: Tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode_name": self.mode_name,
            "active_count": self.active_count,
            "ranked_skus": list(self.ranked_skus),
            "scores_by_sku": dict(self.scores_by_sku),
            "gust_mean": self.gust_mean,
            "gust_variance": self.gust_variance,
            "weights_after_step": list(self.weights_after_step),
        }


@dataclass(frozen=True)
class FiveStateParityReport:
    """Cross-mode parity report asserting single/micro/full/shuffled/sharded equivalence."""

    modes: Tuple[ModeRunDigest, ...]
    rank_order_exact: bool
    max_score_residual: float
    max_mean_residual: float
    max_variance_residual: float
    max_weight_residual: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "modes": [m.to_dict() for m in self.modes],
            "rank_order_exact": self.rank_order_exact,
            "max_score_residual": self.max_score_residual,
            "max_mean_residual": self.max_mean_residual,
            "max_variance_residual": self.max_variance_residual,
            "max_weight_residual": self.max_weight_residual,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class PrePostReconciliation:
    """Reconciliation comparing pre-batch single evaluation against post-batch micro-batch ranking."""

    pre_order: Tuple[str, ...]
    post_order: Tuple[str, ...]
    order_identical: bool
    max_score_residual: float
    reconciled: bool

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["pre_order"] = list(self.pre_order)
        data["post_order"] = list(self.post_order)
        return data


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Throughput, tail latency, and tracemalloc memory footprint metrics."""

    records_processed: int
    batch_size: int
    batch_count: int
    elapsed_sec: float
    throughput_rps: float
    p95_ms: float
    peak_kb: float
    p95_limit_ms: float = 50.0
    peak_limit_kb: float = 1024.0

    @property
    def sla_passed(self) -> bool:
        """True when P95 latency and peak memory stay within the contracted hard limits."""
        return self.p95_ms <= self.p95_limit_ms and self.peak_kb <= self.peak_limit_kb

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["sla_passed"] = self.sla_passed
        return data


@dataclass(frozen=True)
class FaultReplaySummary:
    """End-to-end verification bundle covering all numerical and state invariants."""

    five_state_parity: FiveStateParityReport
    pre_post_reconciliation: PrePostReconciliation
    large_offset_variance_error: float
    extreme_scale_finite: bool
    spike_quarantined_and_tail_preserved: bool
    rule_switch_cleared_buffer: bool
    optimistic_lock_rejected_stale: bool
    shard_retraction_restored_checkpoint: bool
    benchmark: BenchmarkMetrics
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "five_state_parity": self.five_state_parity.to_dict(),
            "pre_post_reconciliation": self.pre_post_reconciliation.to_dict(),
            "large_offset_variance_error": self.large_offset_variance_error,
            "extreme_scale_finite": self.extreme_scale_finite,
            "spike_quarantined_and_tail_preserved": self.spike_quarantined_and_tail_preserved,
            "rule_switch_cleared_buffer": self.rule_switch_cleared_buffer,
            "optimistic_lock_rejected_stale": self.optimistic_lock_rejected_stale,
            "shard_retraction_restored_checkpoint": self.shard_retraction_restored_checkpoint,
            "benchmark_sla": self.benchmark.to_dict(),
            "all_passed": self.all_passed,
        }
