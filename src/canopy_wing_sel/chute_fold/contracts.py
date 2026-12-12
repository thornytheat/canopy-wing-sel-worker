"""Contracts for associative multi-airspace shard moment reduction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Tuple


@dataclass(frozen=True)
class ExactChannelState:
    """Lossless rational sufficient statistics for one telemetry channel."""

    channel_name: str
    count: int
    total_weight: Fraction
    anchor: Fraction
    shifted_sum: Fraction
    shifted_sq_sum: Fraction
    min_value: Fraction | None
    max_value: Fraction | None

    def to_summary(self) -> "ChannelMomentSummary":
        if self.count == 0 or self.total_weight == 0:
            return ChannelMomentSummary(self.channel_name, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        mean_shift = self.shifted_sum / self.total_weight
        exact_mean = self.anchor + mean_shift
        exact_var = max(Fraction(0), (self.shifted_sq_sum / self.total_weight) - (mean_shift * mean_shift))
        var_f = float(exact_var)
        return ChannelMomentSummary(
            self.channel_name, self.count, float(self.total_weight), float(exact_mean),
            var_f, var_f ** 0.5,
            float(self.min_value) if self.min_value is not None else 0.0,
            float(self.max_value) if self.max_value is not None else 0.0,
        )


@dataclass(frozen=True)
class ChannelMomentSummary:
    """Floating-point readout converted once from exact rational state."""

    channel_name: str
    count: int
    total_weight: float
    mean: float
    variance: float
    std_dev: float
    min_value: float
    max_value: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShardAggregate:
    """Associative aggregate over one airspace shard or merged multi-shard window."""

    shard_label: str
    source_shards: Tuple[str, ...]
    active_count: int
    masked_skipped: int
    raw_states: Tuple[ExactChannelState, ...]
    scaled_states: Tuple[ExactChannelState, ...]

    def raw_summaries(self) -> Tuple[ChannelMomentSummary, ...]:
        return tuple(state.to_summary() for state in self.raw_states)

    def scaled_summaries(self) -> Tuple[ChannelMomentSummary, ...]:
        return tuple(state.to_summary() for state in self.scaled_states)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_label": self.shard_label,
            "source_shards": list(self.source_shards),
            "active_count": self.active_count,
            "masked_skipped": self.masked_skipped,
            "raw_moments": [s.to_dict() for s in self.raw_summaries()],
            "scaled_moments": [s.to_dict() for s in self.scaled_summaries()],
        }


@dataclass(frozen=True)
class FoldDigestReport:
    """Deterministic fingerprint comparing two folded aggregates."""

    max_mean_residual: float
    max_variance_residual: float
    exact_match: bool
    active_count_match: bool
