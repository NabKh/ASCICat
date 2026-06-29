"""PillarAggregator - combine multiple descriptor scores into one pillar score.

A pillar may have several descriptors (e.g. cost = $/kg AND HHI; activity =
ΔG_H AND log(i₀)). This module supplies four well-studied combination rules,
exposed via a registry pattern paralleling :mod:`ascicat.scoring_registry`.

Conventions
-----------
- Aggregators take ``scores`` of shape ``(n_candidates, n_descriptors)`` and
  ``weights`` of shape ``(n_descriptors,)`` and return a 1-D array of length
  ``n_candidates``. A 1-D ``scores`` array is treated as a single descriptor.
- ``weights`` must be non-negative and sum to 1 (validated). Equal weights
  are appropriate when the user has no preference.
- NaN propagates: any NaN in a *weighted* descriptor causes the candidate's
  pillar score to be NaN. Zero-weight descriptors are exempt - their NaN /
  zero values do not contaminate the result.
- All outputs are clipped to [0, 1].

The four rules
--------------
- **weighted_sum** (default): ``Σ w_i s_i``. *Compensatory*: a strength in
  one descriptor offsets a weakness in another.
- **geometric_mean**: ``∏ s_i^{w_i}``. *Multiplicative*: any score of 0
  produces a final score of 0; rewards balanced strength.
- **min_worst**: ``min_i s_i`` (over weighted descriptors only).
  *Strict*: a candidate is no better than its worst leg.
- **tchebycheff**: ``1 - max_i { λ_i · (1 - s_i) }`` with ``λ_i = w_i / max_j w_j``.
  *Pareto-aware* weighted Tchebycheff scalarisation (Steuer 1986; Sawaragi,
  Nakayama, Tanino 1985). Weights are rescaled so the largest equals 1, so
  equal weights give ``λ_i = 1`` and the rule reduces exactly to ``min_worst``.

References
----------
- Steuer, R. E. *Multiple Criteria Optimization: Theory, Computation, and
  Application*. Wiley (1986). - weighted-sum & Tchebycheff.
- Sawaragi, Y.; Nakayama, H.; Tanino, T. *Theory of Multiobjective
  Optimization*. Academic Press (1985). - Tchebycheff method.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

AggregatorFunction = Callable[[Any, Any], np.ndarray]


class _AggregatorRegistry:
    """Internal aggregator-function registry. Module-level singleton
    ``PillarAggregator`` is the public handle."""

    def __init__(self) -> None:
        self._fns: dict[str, AggregatorFunction] = {}

    def register(self, name: str) -> Callable[[AggregatorFunction], AggregatorFunction]:
        def deco(fn: AggregatorFunction) -> AggregatorFunction:
            if name in self._fns:
                raise ValueError(f"aggregator {name!r} already registered")
            self._fns[name] = fn
            return fn

        return deco

    def get(self, name: str) -> AggregatorFunction:
        if name not in self._fns:
            raise KeyError(
                f"unknown aggregator {name!r}; registered: {sorted(self._fns)}"
            )
        return self._fns[name]

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._fns))

    def __contains__(self, name: str) -> bool:
        return name in self._fns


PillarAggregator = _AggregatorRegistry()


# ---------- shared validation ----------


def _validate_inputs(
    scores: Any, weights: Any
) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=float)
    w = np.asarray(weights, dtype=float)

    if s.ndim == 1:
        s = s.reshape(-1, 1)
    if s.ndim != 2:
        raise ValueError(f"scores must be 1-D or 2-D, got shape {s.shape}")
    if w.ndim != 1:
        raise ValueError(f"weights must be 1-D, got shape {w.shape}")
    if s.shape[1] != w.shape[0]:
        raise ValueError(
            f"scores has {s.shape[1]} descriptor column(s) but weights has "
            f"{w.shape[0]} entry/entries"
        )
    if w.shape[0] == 0:
        raise ValueError("weights must have at least one entry")
    if (w < 0).any():
        raise ValueError(f"weights must be ≥ 0, got {w.tolist()}")
    if not np.isclose(w.sum(), 1.0, atol=1e-6):
        raise ValueError(f"weights must sum to 1, got {w.sum()}")
    return s, w


# ---------- the four aggregators ----------


@PillarAggregator.register("weighted_sum")
def weighted_sum(scores: Any, weights: Any) -> np.ndarray:
    """Compensatory weighted sum: ``Σ_i w_i · s_i``.

    Strength in one descriptor offsets weakness in another. This is the
    natural default and reduces to the legacy formula when a pillar has a single
    descriptor (with weight 1).
    """
    s, w = _validate_inputs(scores, weights)
    # Zero-weight descriptors must not contaminate the sum (NaN · 0 = NaN),
    # so blank their columns before the weighted dot product.
    s = np.where(w[None, :] > 0.0, s, 0.0)
    return np.clip(s @ w, 0.0, 1.0)


@PillarAggregator.register("geometric_mean")
def geometric_mean(scores: Any, weights: Any) -> np.ndarray:
    """Multiplicative weighted geometric mean: ``∏_i s_i^{w_i}``.

    Equivalent to ``exp( Σ_i w_i · ln s_i )``. If any *weighted* descriptor
    score is exactly 0, the geometric mean is 0 (so this rule punishes
    weakness in *any* leg). Zero-weight descriptors are skipped - their
    values (including NaN or 0) do not affect the result.
    """
    s, w = _validate_inputs(scores, weights)
    n_candidates = s.shape[0]
    log_sum = np.zeros(n_candidates, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_s = np.log(s)  # log(0) = -inf, log(NaN) = NaN, log(<0) = NaN

    for j in range(s.shape[1]):
        if w[j] == 0.0:
            continue
        log_sum = log_sum + w[j] * log_s[:, j]

    return np.clip(np.exp(log_sum), 0.0, 1.0)


@PillarAggregator.register("min_worst")
def min_worst(scores: Any, weights: Any) -> np.ndarray:
    """Strict worst-case: ``min_i s_i`` over weighted descriptors.

    Zero-weight descriptors are excluded (their value cannot determine the
    pillar score). Weights are otherwise unused - their magnitudes do not
    enter the min-rule. They are still validated to keep the API uniform
    across aggregators.
    """
    s, w = _validate_inputs(scores, weights)
    if (w == 0.0).any():
        masked = np.where(w[None, :] > 0.0, s, np.inf)
        return np.clip(np.min(masked, axis=1), 0.0, 1.0)
    return np.clip(np.min(s, axis=1), 0.0, 1.0)


@PillarAggregator.register("tchebycheff")
def tchebycheff(scores: Any, weights: Any) -> np.ndarray:
    """Pareto-aware weighted Tchebycheff: ``1 - max_i { λ_i · (1 - s_i) }``
    with ``λ_i = w_i / max_j w_j``.

    Penalises the largest (rescaled-)weighted gap to the ideal point
    (s = 1). Weights are rescaled so the largest equals 1; with equal
    weights every ``λ_i = 1`` and the rule reduces exactly to
    ``1 - max_i (1 - s_i) = min_i s_i`` - i.e. it coincides with
    ``min_worst``. With unequal weights the gaps are softly preference-
    weighted while keeping a Pareto-frontier interpretation. This is the
    plain (non-augmented) weighted Tchebycheff scalarisation
    (Steuer 1986; Sawaragi, Nakayama, Tanino 1985).

    Zero-weight descriptors contribute zero to the gap - they cannot
    determine the score (and their NaN/0 values do not contaminate it).
    """
    s, w = _validate_inputs(scores, weights)
    lam = w / w.max()
    gaps = (1.0 - s) * lam[None, :]
    # Zero-weight columns must not poison the max via NaN · 0 = NaN.
    gaps = np.where(w[None, :] > 0.0, gaps, 0.0)
    return np.clip(1.0 - np.max(gaps, axis=1), 0.0, 1.0)
