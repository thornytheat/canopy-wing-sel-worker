"""Rule-generation-locked canopy ranker with exact micro-batch gradient accumulation."""

from .contracts import (
    CanopyCatalogSpec, GradientAccumAudit, RankedCanopyCandidate,
    RankerHyperParams, RankerSnapshot, RuleGenerationMismatchError,
)
from .service import CanopyRankerEngine, load_canopy_catalog

__all__ = [
    "CanopyCatalogSpec", "CanopyRankerEngine", "GradientAccumAudit",
    "RankedCanopyCandidate", "RankerHyperParams", "RankerSnapshot",
    "RuleGenerationMismatchError", "load_canopy_catalog",
]
