"""ASCICalculator - the main orchestrator.

Given a :class:`ReactionConfig` and a candidate dataframe, this class
runs the full ASCI pipeline:

::

    input dataframe
        ↓
    column validation (all required columns present)
        ↓
    per-descriptor scoring (ScoringRegistry)
        ↓
    pillar aggregation (PillarAggregator) of descriptors
        ↓
    guard multiplication (binary_guard / soft-penalty descriptors)
        ↓
    top-level weighted sum of pillar scores → ASCI
        ↓
    rank (descending; NaN-scored catalysts get no rank, <NA>)
        ↓
    output dataframe with all intermediate columns preserved

Output columns
--------------
For an input dataframe with N catalysts, the output has the same N rows in
the same order plus these extra columns:

- ``s_{descriptor.name}`` - per-descriptor score in [0, 1]. One column per
  descriptor across all three pillars. ``Guard`` scores get the prefix
  ``g_{descriptor.name}``.
- ``S_activity`` / ``S_stability`` / ``S_cost`` - per-pillar score in [0, 1]
  (after aggregation and guard multiplication).
- ``ASCI_score`` - the final score.
- ``rank`` - 1-based competition rank, descending by ASCI (exact ties share
  the better rank); rows with an undefined (NaN) score get no rank (pandas
  ``<NA>`` in a nullable Int64 column).

Pillar score computation
------------------------
For pillar P with descriptors :math:`d_1, \\dots, d_k` (weights
:math:`w_1, \\dots, w_k`), aggregator A, and guards :math:`g_1, \\dots, g_m`:

.. math::
   S_P =\\, A\\!\\left(\\,
     \\big[s(d_1)(x), \\dots, s(d_k)(x)\\big],\\,
     [w_1, \\dots, w_k]
   \\right) \\;\\cdot\\; \\prod_{i=1}^{m} g_i(x).

A guard with ``binary_guard(predicate, passes_score=1, fails_score=0)``
hard-zeros failing rows; ``fails_score=0.3`` produces a soft penalty.

Reproducibility
---------------
Calls are pure: no global state, no I/O, no random sampling. Two calls
with the same config and same dataframe return the same dataframe.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ascicat.aggregator import PillarAggregator
from ascicat.scoring_registry import ScoringRegistry
from ascicat.spec import (
    PILLAR_NAMES,
    DescriptorSpec,
    PillarSpec,
    ReactionConfig,
)


class ASCICalculator:
    """The ASCI calculator.

    Parameters
    ----------
    config : ReactionConfig
        The (immutable) reaction configuration. The same calculator can be
        rerun on multiple dataframes; each call validates its input.
    """

    #: Output columns the calculator emits; descriptor / guard names that
    #: collide with these would have their input data silently overwritten.
    _RESERVED_OUTPUT_COLUMNS: frozenset[str] = frozenset(
        {"ASCI_score", "rank", "S_activity", "S_stability", "S_cost"}
    )

    def __init__(self, config: ReactionConfig) -> None:
        if not isinstance(config, ReactionConfig):
            raise TypeError(
                f"config must be a ReactionConfig, got {type(config).__name__}"
            )
        self._validate_no_reserved_collisions(config)
        self._config = config

    @classmethod
    def _validate_no_reserved_collisions(cls, config: ReactionConfig) -> None:
        """Reject configs whose descriptor / guard names would clobber the
        calculator's reserved output columns. Catches user mistakes early
        (at config construction) rather than silently destroying data when
        ``rank()`` runs."""
        offenders: list[str] = []
        for pillar in config.pillars.values():
            for d in pillar.descriptors:
                if d.name in cls._RESERVED_OUTPUT_COLUMNS:
                    offenders.append(f"descriptor {d.name!r} in pillar {pillar.name!r}")
                if (f"s_{d.name}" in cls._RESERVED_OUTPUT_COLUMNS):
                    offenders.append(
                        f"descriptor {d.name!r} would emit reserved column "
                        f"'s_{d.name}'"
                    )
            for g in pillar.guards:
                if g.name in cls._RESERVED_OUTPUT_COLUMNS:
                    offenders.append(f"guard {g.name!r} in pillar {pillar.name!r}")
        if offenders:
            raise ValueError(
                "config has descriptor / guard names that collide with "
                f"calculator reserved output columns "
                f"({sorted(cls._RESERVED_OUTPUT_COLUMNS)}): {offenders}. "
                "Rename the offending columns or use a stable alias."
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def config(self) -> ReactionConfig:
        return self._config

    def rank(
        self,
        df: pd.DataFrame,
        *,
        weights: tuple[float, float, float] | None = None,
        include_descriptor_scores: bool = True,
    ) -> pd.DataFrame:
        """Compute ASCI scores and rank catalysts.

        Parameters
        ----------
        df : pandas.DataFrame
            Candidate set. Must contain every column listed by
            :meth:`ReactionConfig.all_required_columns`.
        weights : (float, float, float), optional
            Override the config's ``default_weights`` for this call.
            Must be non-negative and sum to 1.
        include_descriptor_scores : bool, optional
            If True (default), per-descriptor and per-pillar score columns
            are appended to the output. If False, only ``ASCI_score`` and
            ``rank`` are added.

        Returns
        -------
        pandas.DataFrame
            Same row count and order as ``df``, with extra score columns.

        Raises
        ------
        KeyError
            If a required column is missing from ``df``.
        ValueError
            If ``weights`` are invalid.
        """
        self._validate_dataframe(df)
        eff_weights = self._resolve_weights(weights)

        out = df.copy()
        pillar_scores: dict[str, np.ndarray] = {}

        for pillar_name in PILLAR_NAMES:
            pillar = self._config.pillars[pillar_name]
            score, descriptor_scores, guard_scores = self._score_pillar(df, pillar)
            pillar_scores[pillar_name] = score

            if include_descriptor_scores:
                for d, s in zip(pillar.descriptors, descriptor_scores, strict=False):
                    out[f"s_{d.name}"] = s
                for g, s in zip(pillar.guards, guard_scores, strict=False):
                    out[f"g_{g.name}"] = s
                out[f"S_{pillar_name}"] = score

        asci = (
            eff_weights[0] * pillar_scores["activity"]
            + eff_weights[1] * pillar_scores["stability"]
            + eff_weights[2] * pillar_scores["cost"]
        )
        out["ASCI_score"] = asci
        out["rank"] = self._compute_rank(asci)
        return out

    # ------------------------------------------------------------------
    # Lower-level scoring methods (public for inspection / sensitivity)
    # ------------------------------------------------------------------

    def score_descriptor(
        self, df: pd.DataFrame, descriptor: DescriptorSpec
    ) -> np.ndarray:
        """Compute per-row scores for one descriptor."""
        if descriptor.name not in df.columns:
            raise KeyError(
                f"descriptor column {descriptor.name!r} missing from dataframe"
            )
        scorer = ScoringRegistry.get(descriptor.scoring)
        values = df[descriptor.name].to_numpy(dtype=float, na_value=np.nan)
        return scorer(values, descriptor.params)

    def score_pillar(
        self, df: pd.DataFrame, pillar: PillarSpec
    ) -> np.ndarray:
        """Compute the aggregated, guard-multiplied score for one pillar."""
        score, _, _ = self._score_pillar(df, pillar)
        return score

    def asci_score(
        self,
        df: pd.DataFrame,
        *,
        weights: tuple[float, float, float] | None = None,
    ) -> np.ndarray:
        """Compute ASCI scores only (no per-descriptor / per-pillar columns)."""
        self._validate_dataframe(df)
        eff_weights = self._resolve_weights(weights)
        s_act = self.score_pillar(df, self._config.activity)
        s_stab = self.score_pillar(df, self._config.stability)
        s_cost = self.score_pillar(df, self._config.cost)
        return eff_weights[0] * s_act + eff_weights[1] * s_stab + eff_weights[2] * s_cost

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _score_pillar(
        self, df: pd.DataFrame, pillar: PillarSpec
    ) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """Score one pillar; return (pillar_score, per_descriptor_scores,
        per_guard_scores). Per-descriptor lists preserve PillarSpec order."""
        # Descriptor scores stacked into (n_candidates, n_descriptors)
        descriptor_scores: list[np.ndarray] = [
            self.score_descriptor(df, d) for d in pillar.descriptors
        ]
        stack = np.column_stack(descriptor_scores)  # (n, k)

        aggregator = PillarAggregator.get(pillar.aggregator)
        weights = np.asarray(pillar.aggregator_weights, dtype=float)
        pillar_score = aggregator(stack, weights)

        # Guards multiply the result. NaN in guard column propagates.
        guard_scores: list[np.ndarray] = []
        for guard in pillar.guards:
            g_score = self.score_descriptor(df, guard)
            guard_scores.append(g_score)
            pillar_score = pillar_score * g_score

        # Re-clip after guard multiplication (guards are in [0,1] so
        # multiplication preserves [0,1], but float round-off can sneak).
        pillar_score = np.clip(pillar_score, 0.0, 1.0)
        return pillar_score, descriptor_scores, guard_scores

    def _validate_dataframe(self, df: pd.DataFrame) -> None:
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"input must be a pandas DataFrame, got {type(df).__name__}"
            )
        required = set(self._config.all_required_columns())
        missing = required - set(df.columns)
        if missing:
            raise KeyError(
                f"input dataframe is missing required column(s): "
                f"{sorted(missing)}"
            )
        if len(df) == 0:
            raise ValueError("input dataframe is empty")

    def _resolve_weights(
        self, weights: tuple[float, float, float] | None
    ) -> tuple[float, float, float]:
        if weights is None:
            return self._config.default_weights
        w = tuple(float(x) for x in weights)
        if len(w) != 3:
            raise ValueError(f"weights must have 3 entries, got {len(w)}")
        if not all(np.isfinite(x) for x in w):
            raise ValueError(f"weights must be finite, got {w}")
        if any(x < 0 for x in w):
            raise ValueError(f"weights must be ≥ 0, got {w}")
        if abs(sum(w) - 1.0) > 1e-6:
            raise ValueError(f"weights must sum to 1, got {sum(w)}")
        return w  # type: ignore[return-value]

    @staticmethod
    def _compute_rank(asci: np.ndarray) -> pd.api.extensions.ExtensionArray:
        """1-based descending competition rank (best = 1; exact ties share
        the better rank). NaN-scored rows get no rank: pandas <NA> (Int64
        nullable).

        Returns a positional ``IntegerArray`` (rather than a Series with
        its own index) so assignment to a DataFrame works for any caller's
        index - including duplicate indices, which would otherwise trigger
        ambiguous label-alignment in pandas.
        """
        from pandas.arrays import IntegerArray

        s = pd.Series(asci)
        # method='min': ties get the lowest rank in the tie group
        # ascending=False: largest ASCI gets rank 1
        # na_option='bottom': NaN ASCI rows still get a numeric rank, but we
        # surface them as <NA> via the mask below.
        ranks = s.rank(method="min", ascending=False, na_option="bottom").to_numpy()
        nan_mask = np.isnan(np.asarray(asci, dtype=float))
        # Replace any NaN-rank positions with a placeholder int (the mask
        # makes the value invisible).
        values = np.where(nan_mask, 0, ranks).astype(np.int64)
        return IntegerArray(values, mask=nan_mask)
