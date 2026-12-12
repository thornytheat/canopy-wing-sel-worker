"""Five-state parity verification, pre/post batch reconciliation, and throughput benchmarks."""

from .contracts import (
    BenchmarkMetrics, FaultReplaySummary, FiveStateParityReport, ModeRunDigest, PrePostReconciliation,
)
from .service import (
    generate_synthetic_sorties, reconcile_pre_post_batches,
    run_five_state_parity, run_full_fault_replay, run_throughput_benchmark,
)

__all__ = [
    "BenchmarkMetrics", "FaultReplaySummary", "FiveStateParityReport",
    "ModeRunDigest", "PrePostReconciliation", "generate_synthetic_sorties",
    "reconcile_pre_post_batches", "run_five_state_parity",
    "run_full_fault_replay", "run_throughput_benchmark",
]
