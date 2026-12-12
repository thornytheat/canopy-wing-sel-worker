"""Rule-locked canopy ranking model with generation-isolated micro-batch gradient stepping."""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence, Tuple

from canopy_wing_sel.chute_fold.contracts import ShardAggregate
from canopy_wing_sel.gust_fence.contracts import (
    CLEARANCE_CLEARED, CLEARANCE_DOWNWEIGHTED, CLEARANCE_HOLD_WIND,
    CLEARANCE_PRESERVED_TAIL, CLEARANCE_QUARANTINED, FenceDecision,
)
from canopy_wing_sel.wind_rescale.contracts import ScaledWindVector

from .contracts import (
    CanopyCatalogSpec, GradientAccumAudit, RankedCanopyCandidate,
    RankerHyperParams, RankerSnapshot, RuleGenerationMismatchError,
)

CLEARANCE_SCORE_ADJ: Mapping[str, float] = {
    CLEARANCE_CLEARED: 0.15,
    CLEARANCE_PRESERVED_TAIL: 0.22,
    CLEARANCE_DOWNWEIGHTED: -0.18,
    CLEARANCE_HOLD_WIND: -0.75,
    CLEARANCE_QUARANTINED: -1.50,
}
CLEARANCE_SEVERITY: Mapping[str, int] = {
    CLEARANCE_PRESERVED_TAIL: 0,
    CLEARANCE_CLEARED: 1,
    CLEARANCE_DOWNWEIGHTED: 2,
    CLEARANCE_HOLD_WIND: 3,
    CLEARANCE_QUARANTINED: 4,
}


def load_canopy_catalog(config_path: str | Path | None = None) -> dict[str, CanopyCatalogSpec]:
    """Load main canopy reference envelopes from config/canopy_models.json."""
    path = Path(config_path) if config_path else Path(__file__).resolve().parents[3] / "config" / "canopy_models.json"
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    catalog: dict[str, CanopyCatalogSpec] = {}
    for entry in raw.get("models", []):
        sku = str(entry["canopy_sku"]).strip().upper()
        catalog[sku] = CanopyCatalogSpec(
            sku, str(entry.get("family", "Standard")), float(entry.get("area_sqft", 190.0)),
            float(entry.get("aspect_ratio", 2.3)), float(entry.get("min_wl_psf", 0.7)),
            float(entry.get("max_wl_psf", 1.8)), float(entry.get("max_surface_gust_kt", 20.0)),
            str(entry.get("min_jump_tier", "LICENSE_A")), float(entry.get("flare_authority", 0.80)),
        )
    return catalog


def _catalog_envelope_fit(canopy_sku: str, wing_loading_psf: float, catalog: Mapping[str, CanopyCatalogSpec]) -> float:
    spec = catalog.get(canopy_sku)
    if spec is None or not math.isfinite(wing_loading_psf) or wing_loading_psf <= 0.0:
        return 0.0
    mid_wl = 0.5 * (spec.min_wl_psf + spec.max_wl_psf)
    half_span = max(0.15, 0.5 * (spec.max_wl_psf - spec.min_wl_psf))
    distance = abs(wing_loading_psf - mid_wl) / half_span
    return max(-0.45, 0.25 * (1.0 - distance)) + (0.12 * spec.flare_authority)


class CanopyRankerEngine:
    """Linear regularized canopy ranker enforcing rule-gen gradient buffer isolation."""

    def __init__(
        self,
        rule_gen: str = "dz-safety-2026-r1",
        params: RankerHyperParams | None = None,
        catalog: Mapping[str, CanopyCatalogSpec] | None = None,
    ) -> None:
        self._params = params or RankerHyperParams()
        self._catalog = dict(catalog) if catalog is not None else load_canopy_catalog()
        self._active_rule_gen = rule_gen
        self._weights = list(self._params.default_weights)
        self._bias = float(self._params.default_bias)
        self._step_count = 0
        self._generation_resets = 0
        self._grad_acc: list[Fraction] = [Fraction(0) for _ in range(5)]
        self._accum_weight = Fraction(0)
        self._accum_samples = 0

    @property
    def active_rule_gen(self) -> str:
        return self._active_rule_gen

    def snapshot(self) -> RankerSnapshot:
        w = self._weights
        return RankerSnapshot(
            self._active_rule_gen, (w[0], w[1], w[2], w[3]), self._bias,
            self._step_count, self._accum_samples, self._generation_resets,
        )

    def load_snapshot(self, rule_gen: str, weights: Sequence[float], bias: float, step_count: int) -> None:
        if len(weights) != 4:
            raise ValueError(f"Expected 4 ranker weights, got {len(weights)}")
        self._active_rule_gen = rule_gen
        self._weights = [float(w) for w in weights]
        self._bias = float(bias)
        self._step_count = int(step_count)
        self._clear_grad_buffer()

    def _clear_grad_buffer(self) -> int:
        discarded = self._accum_samples
        self._grad_acc = [Fraction(0) for _ in range(5)]
        self._accum_weight = Fraction(0)
        self._accum_samples = 0
        return discarded

    def switch_rule_generation(self, new_rule_gen: str, reset_weights: bool = False) -> GradientAccumAudit:
        """Switch safety rule generation and atomically purge pending gradient buffers."""
        prev = self._active_rule_gen
        discarded = self._clear_grad_buffer()
        self._active_rule_gen = new_rule_gen
        if prev != new_rule_gen:
            self._generation_resets += 1
        if reset_weights:
            self._weights = list(self._params.default_weights)
            self._bias = float(self._params.default_bias)
        return GradientAccumAudit("rule_generation_switch", prev, new_rule_gen, 0, discarded, 0.0, 0.0, self._step_count)

    def accumulate_microbatch(
        self,
        vectors: Iterable[ScaledWindVector],
        fence_weights: Mapping[Tuple[str, str, str, int], float],
        rule_gen: str,
    ) -> int:
        """Accumulate exact rational gradients for active non-quarantined slots."""
        if rule_gen != self._active_rule_gen:
            raise RuleGenerationMismatchError(
                f"Micro-batch rule_gen '{rule_gen}' does not match active '{self._active_rule_gen}'"
            )
        w_q, b_q = [Fraction(w) for w in self._weights], Fraction(self._bias)
        added = 0
        for vec in sorted(vectors, key=lambda item: item.canonical_key):
            if not vec.active_mask:
                continue
            sample_w = float(fence_weights.get(vec.canonical_key, 1.0))
            if not math.isfinite(sample_w) or sample_w <= 0.0:
                continue
            x_q = [Fraction(vec.scaled_features[i]) if vec.valid_mask[i] else Fraction(0) for i in range(4)]
            err_q = (b_q + sum(w_q[i] * x_q[i] for i in range(4))) - Fraction(vec.target_preference)
            wt_q = Fraction(sample_w)
            for i in range(4):
                self._grad_acc[i] += wt_q * err_q * x_q[i]
            self._grad_acc[4] += wt_q * err_q
            self._accum_weight += wt_q
            self._accum_samples += 1
            added += 1
        return added

    def commit_accumulated_step(self) -> GradientAccumAudit:
        """Normalize accumulated gradients, apply L2 regularization & norm clipping, and step."""
        if self._accum_samples == 0 or self._accum_weight == 0:
            return GradientAccumAudit("noop_empty_buffer", self._active_rule_gen, self._active_rule_gen, 0, 0, 0.0, 0.0, self._step_count)
        l2_q = Fraction(self._params.l2_reg)
        avg_grads = [
            float((self._grad_acc[i] / self._accum_weight) + (l2_q * Fraction(self._weights[i])))
            for i in range(4)
        ]
        avg_grads.append(float(self._grad_acc[4] / self._accum_weight))

        raw_norm = math.hypot(*avg_grads)
        clip_cap = self._params.grad_clip_norm
        scale = (clip_cap / raw_norm) if (raw_norm > clip_cap and raw_norm > 0.0) else 1.0
        clipped = [g * scale for g in avg_grads]
        lr = self._params.learning_rate
        for idx in range(4):
            self._weights[idx] -= lr * clipped[idx]
        self._bias -= lr * clipped[4]

        processed = self._accum_samples
        self._step_count += 1
        self._clear_grad_buffer()
        return GradientAccumAudit(
            "gradient_step_committed", self._active_rule_gen, self._active_rule_gen,
            processed, 0, round(raw_norm, 10), round(math.hypot(*clipped), 10), self._step_count,
        )

    def score_single_vector(self, vec: ScaledWindVector, decision: FenceDecision, agg_gust_mean: float = 0.0) -> Fraction:
        """Compute deterministic exact rational suitability score for one candidate observation."""
        score_q = Fraction(self._bias)
        for idx in range(4):
            if vec.valid_mask[idx]:
                score_q += Fraction(self._weights[idx]) * Fraction(vec.scaled_features[idx])
        wl_val = vec.raw_features[0] if vec.valid_mask[0] else 0.0
        score_q += Fraction(_catalog_envelope_fit(vec.canopy_sku, wl_val, self._catalog))
        score_q += Fraction(CLEARANCE_SCORE_ADJ.get(decision.clearance, 0.0))
        if math.isfinite(agg_gust_mean) and agg_gust_mean > 0.0:
            score_q -= Fraction(0.005) * Fraction(agg_gust_mean)
        return score_q

    def rank_candidates(
        self,
        vectors: Iterable[ScaledWindVector],
        decisions: Sequence[FenceDecision],
        aggregate: ShardAggregate | None = None,
    ) -> Tuple[RankedCanopyCandidate, ...]:
        """Aggregate exact per-SKU suitability scores and emit deterministic candidate ranking."""
        decision_by_key = {dec.canonical_key: dec for dec in decisions}
        agg_gust_mean = 0.0
        if aggregate is not None:
            raw_sums = aggregate.raw_summaries()
            if len(raw_sums) >= 2 and raw_sums[1].count > 0:
                agg_gust_mean = raw_sums[1].mean

        sku_score: dict[str, Fraction] = {}
        sku_wt: dict[str, Fraction] = {}
        sku_wl_num: dict[str, Fraction] = {}
        sku_wl_den: dict[str, Fraction] = {}
        sku_status: dict[str, str] = {}
        sku_tails: dict[str, int] = {}

        for vec in sorted(vectors, key=lambda item: item.canonical_key):
            if not vec.active_mask or vec.canonical_key not in decision_by_key:
                continue
            dec = decision_by_key[vec.canonical_key]
            sku = vec.canopy_sku
            eff_w = Fraction(dec.effective_weight)
            s_score = self.score_single_vector(vec, dec, agg_gust_mean=agg_gust_mean)
            prev = sku_status.get(sku)
            if prev is None or CLEARANCE_SEVERITY[dec.clearance] < CLEARANCE_SEVERITY[prev]:
                sku_status[sku] = dec.clearance
            if dec.tail_protected:
                sku_tails[sku] = sku_tails.get(sku, 0) + 1
            if eff_w > 0:
                sku_score[sku] = sku_score.get(sku, Fraction(0)) + (eff_w * s_score)
                sku_wt[sku] = sku_wt.get(sku, Fraction(0)) + eff_w
                if vec.valid_mask[0]:
                    sku_wl_num[sku] = sku_wl_num.get(sku, Fraction(0)) + (eff_w * Fraction(vec.raw_features[0]))
                    sku_wl_den[sku] = sku_wl_den.get(sku, Fraction(0)) + eff_w
            else:
                sku_score.setdefault(sku, Fraction(0))
                sku_wt.setdefault(sku, Fraction(0))

        unsorted = []
        for sku in sorted(sku_status):
            w_den = sku_wt.get(sku, Fraction(0))
            final_score = float(sku_score[sku] / w_den) if w_den > 0 else CLEARANCE_SCORE_ADJ[CLEARANCE_QUARANTINED]
            wl_den = sku_wl_den.get(sku, Fraction(0))
            mean_wl = float(sku_wl_num[sku] / wl_den) if wl_den > 0 else 0.0
            unsorted.append((final_score, sku, mean_wl, float(w_den), sku_status[sku], sku_tails.get(sku, 0)))

        unsorted.sort(key=lambda item: (-round(item[0], 12), item[1]))
        return tuple(
            RankedCanopyCandidate(
                idx, sku, round(score, 10), round(mean_wl, 6), round(eff_w, 6), status, tail_hits,
                self._active_rule_gen,
                f"rule={self._active_rule_gen}, status={status}, wl={mean_wl:.3f}psf, weight={eff_w:.2f}",
            )
            for idx, (score, sku, mean_wl, eff_w, status, tail_hits) in enumerate(unsorted, start=1)
        )
