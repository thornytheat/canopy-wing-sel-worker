"""Deterministic multi-airspace shard reduction with exact rational shifted moments."""

from .contracts import ChannelMomentSummary, ExactChannelState, FoldDigestReport, ShardAggregate
from .service import (
    compare_aggregates, empty_channel_state, fold_exact_channel,
    fold_microbatch_sequence, fold_vector_shard, merge_channel_states,
    merge_shard_aggregates, summarize_channel_state,
)

__all__ = [
    "ChannelMomentSummary", "ExactChannelState", "FoldDigestReport", "ShardAggregate",
    "compare_aggregates", "empty_channel_state", "fold_exact_channel",
    "fold_microbatch_sequence", "fold_vector_shard", "merge_channel_states",
    "merge_shard_aggregates", "summarize_channel_state",
]
