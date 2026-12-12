"""Contracts for safety-rule-locked canopy selection ranking and gradient updates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Tuple


class RuleGenerationMismatchError(RuntimeError):
    """Raised when micro-batch gradients arrive under an unactivated safety rule generation."""


@dataclass(frozen=True)
class CanopyCatalogSpec:
    """Reference aerodynamic envelope for one main canopy SKU."""

    canopy_sku: str
    family: str
    area_sqft: float
    aspect_ratio: float
    min_wl_psf: float
    max_wl_psf: float
    max_surface_gust_kt: float
    min_jump_tier: str
    flare_authority: float


@dataclass(frozen=True)
class RankerHyperParams:
    """Regularization, learning rate, and clipping settings for canopy ranking."""

    learning_rate: float = 0.08
    l2_reg: float = 0.02
    grad_clip_norm: float = 1.5
    default_weights: Tuple[float, float, float, float] = (0.42, -0.36, -0.28, 0.24)
    default_bias: float = 0.50


@dataclass(frozen=True)
class RankerSnapshot:
    """Serializable ranker weights locked to a safety rule generation."""

    rule_gen: str
    weights: Tuple[float, float, float, float]
    bias: float
    step_count: int
    pending_accum_samples: int
    generation_resets: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class GradientAccumAudit:
    """Audit event emitted on rule-generation reset or clipped gradient step."""

    action: str
    previous_rule_gen: str
    active_rule_gen: str
    samples_processed: int
    discarded_pending_samples: int
    raw_grad_norm: float
    clipped_grad_norm: float
    step_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RankedCanopyCandidate:
    """Deterministic ranked canopy recommendation with safety clearance metadata."""

    rank: int
    canopy_sku: str
    score: float
    mean_wing_loading_psf: float
    effective_sample_weight: float
    clearance_status: str
    tail_protected_hits: int
    rule_gen: str
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
