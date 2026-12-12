"""Dropzone sortie telemetry intake, window clipping, and micro-batch slicing."""

from .contracts import (
    CanopySortieRecord, DropzoneWindowSpec, IntakeBatchStats,
    MicroBatchSlice, NormalizedSortieSlot, SortiePartitionPlan,
)
from .service import (
    build_canonical_key, clip_release_window, ingest_dropzone_batch,
    parse_sortie_record, partition_by_airspace_shard, slice_canonical_microbatches,
)

__all__ = [
    "CanopySortieRecord", "DropzoneWindowSpec", "IntakeBatchStats",
    "MicroBatchSlice", "NormalizedSortieSlot", "SortiePartitionPlan",
    "build_canonical_key", "clip_release_window", "ingest_dropzone_batch",
    "parse_sortie_record", "partition_by_airspace_shard", "slice_canonical_microbatches",
]
