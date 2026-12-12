"""Exact rational anchored-moment reduction across single, micro-batch, and sharded runs."""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Iterable, Mapping, Sequence, Tuple

from canopy_wing_sel.wind_rescale.contracts import FEATURE_NAMES, ScaledWindVector

from .contracts import ChannelMomentSummary, ExactChannelState, FoldDigestReport, ShardAggregate


def _to_exact_fraction(value: float) -> Fraction:
    if not math.isfinite(value):
        raise ValueError(f"Cannot convert non-finite value to exact rational: {value}")
    return Fraction(value)


def empty_channel_state(channel_name: str) -> ExactChannelState:
    """Construct the identity element for exact associative channel reduction."""
    z = Fraction(0)
    return ExactChannelState(channel_name, 0, z, z, z, z, None, None)


def _reanchor_state(state: ExactChannelState, new_anchor: Fraction) -> ExactChannelState:
    if state.count == 0 or state.anchor == new_anchor:
        return state
    shift = state.anchor - new_anchor
    new_sum = state.shifted_sum + state.total_weight * shift
    new_sq = state.shifted_sq_sum + (Fraction(2) * shift * state.shifted_sum) + (state.total_weight * shift * shift)
    return ExactChannelState(
        state.channel_name, state.count, state.total_weight,
        new_anchor, new_sum, new_sq, state.min_value, state.max_value,
    )


def merge_channel_states(left: ExactChannelState, right: ExactChannelState) -> ExactChannelState:
    """Associative, commutative merge of two exact rational channel moment states."""
    if left.channel_name != right.channel_name:
        raise ValueError(f"Cannot merge mismatched channels: {left.channel_name} vs {right.channel_name}")
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    cand_min = left.min_value if left.min_value is not None else left.anchor
    other_min = right.min_value if right.min_value is not None else right.anchor
    common_anchor = cand_min if cand_min <= other_min else other_min
    l_norm, r_norm = _reanchor_state(left, common_anchor), _reanchor_state(right, common_anchor)
    l_max = left.max_value if left.max_value is not None else left.anchor
    r_max = right.max_value if right.max_value is not None else right.anchor
    return ExactChannelState(
        left.channel_name, l_norm.count + r_norm.count, l_norm.total_weight + r_norm.total_weight,
        common_anchor, l_norm.shifted_sum + r_norm.shifted_sum, l_norm.shifted_sq_sum + r_norm.shifted_sq_sum,
        common_anchor, l_max if l_max >= r_max else r_max,
    )


def fold_exact_channel(channel_name: str, samples: Sequence[Tuple[float, float]]) -> ExactChannelState:
    """Fold (value, weight) pairs into an exact anchored rational state."""
    valid_pairs = [
        (_to_exact_fraction(val), _to_exact_fraction(wt))
        for val, wt in samples
        if math.isfinite(val) and math.isfinite(wt) and wt > 0.0
    ]
    if not valid_pairs:
        return empty_channel_state(channel_name)
    min_v = min(v for v, _ in valid_pairs)
    max_v = max(v for v, _ in valid_pairs)
    total_w, shifted_sum, shifted_sq = Fraction(0), Fraction(0), Fraction(0)
    for val_q, wt_q in valid_pairs:
        delta = val_q - min_v
        total_w += wt_q
        shifted_sum += wt_q * delta
        shifted_sq += wt_q * delta * delta
    return ExactChannelState(channel_name, len(valid_pairs), total_w, min_v, shifted_sum, shifted_sq, min_v, max_v)


def summarize_channel_state(state: ExactChannelState) -> ChannelMomentSummary:
    """Materialize float moments from an exact rational channel state."""
    return state.to_summary()


def fold_vector_shard(
    vectors: Iterable[ScaledWindVector],
    shard_label: str = "MERGED",
    sample_weights: Mapping[Tuple[str, str, str, int], float] | None = None,
) -> ShardAggregate:
    """Fold ScaledWindVectors into a deterministic exact ShardAggregate."""
    active_count, masked_skipped = 0, 0
    shard_set: set[str] = set()
    raw_samples: list[list[Tuple[float, float]]] = [[], [], [], []]
    scaled_samples: list[list[Tuple[float, float]]] = [[], [], [], []]

    for vec in sorted(vectors, key=lambda item: item.canonical_key):
        if not vec.active_mask:
            masked_skipped += 1
            continue
        wt = 1.0 if sample_weights is None else float(sample_weights.get(vec.canonical_key, 1.0))
        if wt <= 0.0:
            masked_skipped += 1
            continue
        active_count += 1
        shard_set.add(vec.shard_id)
        for idx in range(4):
            if vec.valid_mask[idx]:
                raw_samples[idx].append((vec.raw_features[idx], wt))
                scaled_samples[idx].append((vec.scaled_features[idx], wt))

    raw_states = tuple(fold_exact_channel(FEATURE_NAMES[i], raw_samples[i]) for i in range(4))
    scaled_states = tuple(fold_exact_channel(FEATURE_NAMES[i], scaled_samples[i]) for i in range(4))
    return ShardAggregate(shard_label, tuple(sorted(shard_set)), active_count, masked_skipped, raw_states, scaled_states)


def merge_shard_aggregates(aggregates: Sequence[ShardAggregate], merged_label: str = "MERGED") -> ShardAggregate:
    """Associatively combine multiple ShardAggregate summaries into one unified summary."""
    if not aggregates:
        empties = tuple(empty_channel_state(name) for name in FEATURE_NAMES)
        return ShardAggregate(merged_label, (), 0, 0, empties, empties)
    cur_raw, cur_scaled = list(aggregates[0].raw_states), list(aggregates[0].scaled_states)
    shards: set[str] = set(aggregates[0].source_shards)
    active_total, masked_total = aggregates[0].active_count, aggregates[0].masked_skipped
    for agg in aggregates[1:]:
        shards.update(agg.source_shards)
        active_total += agg.active_count
        masked_total += agg.masked_skipped
        for idx in range(4):
            cur_raw[idx] = merge_channel_states(cur_raw[idx], agg.raw_states[idx])
            cur_scaled[idx] = merge_channel_states(cur_scaled[idx], agg.scaled_states[idx])
    return ShardAggregate(merged_label, tuple(sorted(shards)), active_total, masked_total, tuple(cur_raw), tuple(cur_scaled))


def fold_microbatch_sequence(
    batches: Sequence[Sequence[ScaledWindVector]],
    sample_weights: Mapping[Tuple[str, str, str, int], float] | None = None,
    merged_label: str = "MICROBATCH_MERGED",
) -> ShardAggregate:
    """Reduce a sequence of micro-batches individually and merge their exact summaries."""
    partials = [fold_vector_shard(b, shard_label=f"MB-{i}", sample_weights=sample_weights) for i, b in enumerate(batches)]
    return merge_shard_aggregates(partials, merged_label=merged_label)


def compare_aggregates(baseline: ShardAggregate, candidate: ShardAggregate) -> FoldDigestReport:
    """Measure maximum mean and variance residuals between two ShardAggregates."""
    max_mean_res, max_var_res = 0.0, 0.0
    pairs = list(zip(baseline.raw_summaries(), candidate.raw_summaries())) + list(
        zip(baseline.scaled_summaries(), candidate.scaled_summaries())
    )
    for b_sum, c_sum in pairs:
        max_mean_res = max(max_mean_res, abs(b_sum.mean - c_sum.mean))
        max_var_res = max(max_var_res, abs(b_sum.variance - c_sum.variance))
    exact = max_mean_res == 0.0 and max_var_res == 0.0 and baseline.active_count == candidate.active_count
    return FoldDigestReport(max_mean_res, max_var_res, exact, baseline.active_count == candidate.active_count)
