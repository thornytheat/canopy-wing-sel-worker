"""Unit tests for flare_replay five-state parity, pre/post reconciliation, and benchmarks."""

from __future__ import annotations

import unittest

from canopy_wing_sel.flare_replay.service import (
    generate_synthetic_sorties,
    reconcile_pre_post_batches,
    run_five_state_parity,
    run_full_fault_replay,
    run_throughput_benchmark,
)


class TestFlareReplay(unittest.TestCase):
    def test_five_state_parity_exact_across_all_modes(self) -> None:
        report = run_five_state_parity()
        self.assertTrue(report.passed)
        self.assertTrue(report.rank_order_exact)
        self.assertEqual(len(report.modes), 5)
        self.assertLessEqual(report.max_score_residual, 1e-12)
        self.assertLessEqual(report.max_mean_residual, 1e-12)
        self.assertLessEqual(report.max_variance_residual, 1e-12)
        self.assertLessEqual(report.max_weight_residual, 1e-12)

    def test_pre_post_batch_reconciliation(self) -> None:
        rec = reconcile_pre_post_batches()
        self.assertTrue(rec.reconciled)
        self.assertTrue(rec.order_identical)
        self.assertEqual(rec.pre_order, rec.post_order)
        self.assertLessEqual(rec.max_score_residual, 1e-12)

    def test_full_fault_replay_passes_all_invariants(self) -> None:
        summary = run_full_fault_replay()
        self.assertTrue(summary.all_passed)
        self.assertLessEqual(summary.large_offset_variance_error, 1e-12)
        self.assertTrue(summary.extreme_scale_finite)
        self.assertTrue(summary.spike_quarantined_and_tail_preserved)
        self.assertTrue(summary.rule_switch_cleared_buffer)
        self.assertTrue(summary.optimistic_lock_rejected_stale)
        self.assertTrue(summary.shard_retraction_restored_checkpoint)

    def test_600_sortie_benchmark_meets_p95_and_memory_sla(self) -> None:
        summary = run_full_fault_replay()
        metrics = summary.benchmark
        self.assertEqual(metrics.records_processed, 600)
        self.assertLessEqual(metrics.p95_ms, metrics.p95_limit_ms)
        self.assertLessEqual(metrics.peak_kb, metrics.peak_limit_kb)
        self.assertLessEqual(metrics.p95_ms, 50.0)
        self.assertLessEqual(metrics.peak_kb, 1024.0)
        self.assertTrue(metrics.sla_passed)

    def test_throughput_benchmark_metrics_valid(self) -> None:
        metrics = run_throughput_benchmark(loads=120, batch_size=30)
        self.assertEqual(metrics.records_processed, 120)
        self.assertEqual(metrics.batch_count, 4)
        self.assertGreater(metrics.throughput_rps, 0.0)
        self.assertGreaterEqual(metrics.p95_ms, 0.0)
        self.assertGreater(metrics.peak_kb, 0.0)

    def test_benchmark_rejects_non_positive_args(self) -> None:
        with self.assertRaises(ValueError):
            run_throughput_benchmark(loads=0, batch_size=10)
        with self.assertRaises(ValueError):
            run_throughput_benchmark(loads=10, batch_size=0)

    def test_synthetic_sortie_generator_determinism(self) -> None:
        a = generate_synthetic_sorties(count=15, seed=1425, include_anomalies=True)
        b = generate_synthetic_sorties(count=15, seed=1425, include_anomalies=True)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 18)


if __name__ == "__main__":
    unittest.main()
