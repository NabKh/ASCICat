"""Declarative spec layer - DescriptorSpec, PillarSpec, ReactionConfig.

These three frozen dataclasses describe *what* to compute without saying
*how*. The calculator consumes them and orchestrates scoring,
aggregation, guard checks, and ranking. Specs are immutable so a
``ReactionConfig`` saved to YAML and re-loaded reconstructs an identical
object - important for paper reproducibility.

Layering
--------
::

    DescriptorSpec   - one column: name, units, scoring fn, params, σ-col
        ↓ (list of)
    PillarSpec       - descriptors + aggregator + guards for one pillar
        ↓ (3 of, keyed by 'activity'/'stability'/'cost')
    ReactionConfig - 3 PillarSpecs + reaction conditions + default weights

Validation
----------
Every constructor validates its inputs at ``__post_init__`` time:

- ``DescriptorSpec.scoring`` must be in :data:`ScoringRegistry`.
- ``DescriptorSpec.direction`` must be ``volcano`` / ``lower_better`` /
  ``higher_better``.
- ``PillarSpec.aggregator`` must be in :data:`PillarAggregator`.
- ``PillarSpec.aggregator_weights`` must be non-negative and sum to 1; if
  ``None``, equal weights are used.
- ``ReactionConfig.pillars`` must have exactly the keys
  ``('activity', 'stability', 'cost')``.
- ``ReactionConfig.default_weights`` must be 3 non-negative floats summing
  to 1.

Serialization
-------------
``ReactionConfig`` round-trips via ``to_dict`` / ``from_dict``,
``to_json`` / ``from_json``, ``to_yaml`` / ``from_yaml``. The YAML form is
the canonical "paper appendix" format - ships with each built-in reaction
so users can read, copy, and edit without touching Python.

Citations
---------
Each spec carries an optional ``references`` list of strings (DOIs, arXiv
IDs, or BibTeX keys). Built-in reaction defaults attach citations on every
numeric default so a paper figure traces back to its source paper.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import yaml

from ascicat.aggregator import PillarAggregator
from ascicat.scoring_registry import ScoringRegistry

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

VALID_DIRECTIONS = frozenset({"volcano", "lower_better", "higher_better"})
"""Allowed values for :attr:`DescriptorSpec.direction`."""

PILLAR_NAMES: tuple[str, ...] = ("activity", "stability", "cost")
"""The three required pillar keys, in the order used by ASCICat."""

_WEIGHT_SUM_TOL = 1e-6
"""Tolerance for ``sum(weights) == 1`` checks (handles 1/3 + 1/3 + 1/3 round-off)."""


def _deep_listify(obj: Any) -> Any:
    """Recursively convert tuples to lists. Used in ``to_dict`` so the
    canonical dict form survives a JSON / YAML round-trip without tuple
    vs. list spurious diffs (YAML has no tuple type)."""
    if isinstance(obj, dict):
        return {k: _deep_listify(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_deep_listify(x) for x in obj]
    return obj


# ---------------------------------------------------------------------------
# DescriptorSpec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DescriptorSpec:
    """Declarative specification of one descriptor column.

    Parameters
    ----------
    name : str
        Column name in the candidate dataframe (e.g. ``'dG_H'``).
    units : str
        Physical units for plots and reports (e.g. ``'eV'``, ``'V vs RHE'``,
        ``'$/kg'``).
    scoring : str
        Key into :data:`ascicat.scoring_registry.ScoringRegistry`.
    params : Mapping[str, Any], optional
        Parameters passed to the scoring function (e.g.
        ``{'x_star': 0.0, 'sigma': 0.15}``). Stored as an immutable
        ``MappingProxyType`` after construction.
    direction : str, optional
        Semantic hint for plotters / aggregator selection. One of
        ``'volcano'`` (default), ``'lower_better'``, ``'higher_better'``.
    uncertainty_column : str | None, optional
        Optional column carrying per-candidate σ for this descriptor.
        Used by :class:`SensitivityAnalyzer` to bootstrap rankings under
        descriptor uncertainty. Default ``None``.
    description : str, optional
        One-line human-readable description for tooltips / report headers.
    references : tuple[str, ...], optional
        Citations (DOIs, arXiv IDs, BibTeX keys) for the parameter values.
        Recommended for built-in reaction defaults so every numeric default
        traces back to a paper.

    Raises
    ------
    ValueError
        If ``name`` is empty, ``scoring`` is not registered, or
        ``direction`` is not one of the allowed values.
    """

    name: str
    units: str
    scoring: str
    params: Mapping[str, Any] = field(default_factory=dict)
    direction: str = "volcano"
    uncertainty_column: str | None = None
    description: str = ""
    references: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("DescriptorSpec.name must be a non-empty string")
        if self.scoring not in ScoringRegistry:
            raise ValueError(
                f"DescriptorSpec.scoring={self.scoring!r} not in ScoringRegistry; "
                f"known: {ScoringRegistry.names()}"
            )
        if self.direction not in VALID_DIRECTIONS:
            raise ValueError(
                f"DescriptorSpec.direction={self.direction!r} must be one of "
                f"{sorted(VALID_DIRECTIONS)}"
            )
        # Coerce numeric strings (PyYAML reads "1e5" as a string) and reject
        # non-finite numeric parameters, which would silently give NaN scores.
        params = dict(self.params)
        for key, val in params.items():
            if isinstance(val, str):
                try:
                    num = float(val)
                except ValueError:
                    continue  # genuine string parameter (shape, predicate, ...)
                if math.isfinite(num):
                    params[key] = num
                    continue
                raise ValueError(
                    f"DescriptorSpec {self.name!r}: parameter {key!r}={val!r} "
                    "is not a finite number"
                )
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError(
                    f"DescriptorSpec {self.name!r}: parameter {key!r}={val!r} "
                    "is not a finite number"
                )
        # Freeze mutable containers
        object.__setattr__(self, "params", MappingProxyType(params))
        object.__setattr__(self, "references", tuple(self.references))

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "units": self.units,
            "scoring": self.scoring,
            "params": _deep_listify(dict(self.params)),
            "direction": self.direction,
            "uncertainty_column": self.uncertainty_column,
            "description": self.description,
            "references": list(self.references),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DescriptorSpec:
        if "name" not in d or "scoring" not in d:
            raise KeyError("DescriptorSpec.from_dict requires 'name' and 'scoring'")
        return cls(
            name=d["name"],
            units=d.get("units", ""),
            scoring=d["scoring"],
            params=d.get("params", {}),
            direction=d.get("direction", "volcano"),
            uncertainty_column=d.get("uncertainty_column"),
            description=d.get("description", ""),
            references=tuple(d.get("references", ())),
        )


# ---------------------------------------------------------------------------
# PillarSpec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PillarSpec:
    """Spec for one pillar: its descriptors, how to combine them, and any
    binary guards.

    Parameters
    ----------
    name : str
        One of :data:`PILLAR_NAMES`.
    descriptors : Sequence[DescriptorSpec]
        At least one. Stored as an immutable tuple after construction.
    aggregator : str, optional
        Key into :data:`ascicat.aggregator.PillarAggregator`. Default
        ``'weighted_sum'`` (matches legacy single-descriptor behaviour).
    aggregator_weights : Sequence[float] | None, optional
        Weights to pass to the aggregator. Must be non-negative, equal in
        length to ``descriptors``, and sum to 1. ``None`` → equal weights.
    guards : Sequence[DescriptorSpec], optional
        Binary-guard descriptors (typically using ``binary_guard`` scoring).
        The calculator multiplies each candidate's pillar score by every
        guard's score before returning, so ``fails_score=0`` produces a
        hard reject and ``fails_score=0.3`` produces a soft penalty. Useful
        for "must survive" stability cuts and critical-mineral flags.

    Raises
    ------
    ValueError
        On any of the validation conditions described in the module
        docstring.
    """

    name: str
    descriptors: tuple[DescriptorSpec, ...]
    aggregator: str = "weighted_sum"
    aggregator_weights: tuple[float, ...] | None = None
    guards: tuple[DescriptorSpec, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.name not in PILLAR_NAMES:
            raise ValueError(
                f"PillarSpec.name={self.name!r} must be one of {PILLAR_NAMES}"
            )

        descriptors = tuple(self.descriptors)
        if not descriptors:
            raise ValueError("PillarSpec.descriptors must be non-empty")
        if any(not isinstance(d, DescriptorSpec) for d in descriptors):
            raise TypeError("PillarSpec.descriptors entries must be DescriptorSpec")
        object.__setattr__(self, "descriptors", descriptors)

        guards = tuple(self.guards)
        if any(not isinstance(g, DescriptorSpec) for g in guards):
            raise TypeError("PillarSpec.guards entries must be DescriptorSpec")
        object.__setattr__(self, "guards", guards)

        if self.aggregator not in PillarAggregator:
            raise ValueError(
                f"PillarSpec.aggregator={self.aggregator!r} not in PillarAggregator; "
                f"known: {PillarAggregator.names()}"
            )

        n = len(descriptors)
        if self.aggregator_weights is None:
            object.__setattr__(self, "aggregator_weights", (1.0 / n,) * n)
        else:
            w = tuple(float(x) for x in self.aggregator_weights)
            if len(w) != n:
                raise ValueError(
                    f"aggregator_weights has {len(w)} entries but descriptors "
                    f"has {n}"
                )
            if any(x < 0 for x in w):
                raise ValueError(f"aggregator_weights must be ≥ 0, got {w}")
            if abs(sum(w) - 1.0) > _WEIGHT_SUM_TOL:
                raise ValueError(
                    f"aggregator_weights must sum to 1 (±{_WEIGHT_SUM_TOL:g}), "
                    f"got {sum(w)}"
                )
            object.__setattr__(self, "aggregator_weights", w)

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def descriptor_columns(self) -> tuple[str, ...]:
        """Names of all descriptor columns (no guards, no σ columns)."""
        return tuple(d.name for d in self.descriptors)

    def required_columns(self) -> tuple[str, ...]:
        """Dataframe columns the calculator strictly needs (descriptors and
        guards). Sorted, deduplicated. Uncertainty columns are *not*
        included here - they are read by ``SensitivityAnalyzer`` only
        when uncertainty bootstrap is invoked, so requiring them at every
        ``rank()`` call would be overzealous validation."""
        cols: set[str] = set()
        for d in self.descriptors:
            cols.add(d.name)
        for g in self.guards:
            cols.add(g.name)
        return tuple(sorted(cols))

    def uncertainty_columns(self) -> tuple[str, ...]:
        """Sigma columns referenced by descriptors with non-empty
        ``uncertainty_column``. Used by sensitivity bootstrap."""
        return tuple(
            sorted({d.uncertainty_column for d in self.descriptors if d.uncertainty_column})
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "descriptors": [d.to_dict() for d in self.descriptors],
            "aggregator": self.aggregator,
            "aggregator_weights": list(self.aggregator_weights)
            if self.aggregator_weights is not None
            else None,
            "guards": [g.to_dict() for g in self.guards],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PillarSpec:
        if "name" not in d or "descriptors" not in d:
            raise KeyError("PillarSpec.from_dict requires 'name' and 'descriptors'")
        weights_raw = d.get("aggregator_weights")
        return cls(
            name=d["name"],
            descriptors=tuple(DescriptorSpec.from_dict(x) for x in d["descriptors"]),
            aggregator=d.get("aggregator", "weighted_sum"),
            aggregator_weights=tuple(weights_raw) if weights_raw is not None else None,
            guards=tuple(DescriptorSpec.from_dict(x) for x in d.get("guards", ())),
        )


# ---------------------------------------------------------------------------
# ReactionConfig
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReactionConfig:
    """Top-level reaction config: three pillars + operating conditions +
    pillar weights + citations.

    Parameters
    ----------
    name : str
        Reaction label, e.g. ``'HER'``, ``'OER'``, ``'CO2RR'``.
    pathway : str | None
        For multi-pathway reactions, the specific path
        (e.g. ``'CO_pathway'``); ``None`` for single-product reactions.
    equilibrium_potential : float
        Standard reaction equilibrium potential (V vs RHE). Used by
        η_theo descriptors and bookkeeping.
    operating_conditions : Mapping[str, float]
        User-supplied operating conditions. Conventional keys include
        ``'U_op_V_RHE'``, ``'pH_op'``, ``'T_K'``. Stored as immutable.
    pillars : Mapping[str, PillarSpec]
        Must contain exactly the keys
        ``('activity', 'stability', 'cost')``. The corresponding
        ``PillarSpec.name`` must match its key.
    default_weights : tuple[float, float, float], optional
        ``(w_A, w_S, w_C)`` for the top-level ASCI score. Must be
        non-negative and sum to 1. Default ``(1/3, 1/3, 1/3)``.
    description : str, optional
        Human-readable description of what this config represents.
    references : tuple[str, ...], optional
        Top-level citations (review papers, original descriptor papers).
    """

    name: str
    pathway: str | None
    equilibrium_potential: float
    operating_conditions: Mapping[str, float]
    pillars: Mapping[str, PillarSpec]
    default_weights: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    description: str = ""
    references: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ReactionConfig.name must be a non-empty string")

        # Pillars
        if not isinstance(self.pillars, Mapping):
            raise TypeError("pillars must be a Mapping")
        keys = set(self.pillars.keys())
        if keys != set(PILLAR_NAMES):
            raise ValueError(
                f"pillars must have exactly keys {PILLAR_NAMES}, got "
                f"{sorted(keys)}"
            )
        for k in PILLAR_NAMES:
            ps = self.pillars[k]
            if not isinstance(ps, PillarSpec):
                raise TypeError(f"pillars[{k!r}] must be a PillarSpec")
            if ps.name != k:
                raise ValueError(
                    f"pillars[{k!r}].name must be {k!r}, got {ps.name!r}"
                )
        # Re-key in canonical order so iteration is stable across configs
        ordered = {k: self.pillars[k] for k in PILLAR_NAMES}
        object.__setattr__(self, "pillars", MappingProxyType(ordered))

        # Default weights
        w = tuple(float(x) for x in self.default_weights)
        if len(w) != 3:
            raise ValueError(
                f"default_weights must have exactly 3 entries (A, S, C), "
                f"got {len(w)}"
            )
        if not all(math.isfinite(x) for x in w):
            raise ValueError(f"default_weights must be finite, got {w}")
        if any(x < 0 for x in w):
            raise ValueError(f"default_weights must be ≥ 0, got {w}")
        if abs(sum(w) - 1.0) > _WEIGHT_SUM_TOL:
            raise ValueError(
                f"default_weights must sum to 1 (±{_WEIGHT_SUM_TOL:g}), "
                f"got {sum(w)}"
            )
        object.__setattr__(self, "default_weights", w)

        # Operating conditions: validate values are float-coercible
        try:
            cond = {k: float(v) for k, v in self.operating_conditions.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"operating_conditions values must be numeric: {exc}"
            ) from exc
        object.__setattr__(self, "operating_conditions", MappingProxyType(cond))

        # Equilibrium potential
        try:
            object.__setattr__(
                self, "equilibrium_potential", float(self.equilibrium_potential)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"equilibrium_potential must be numeric: {exc}"
            ) from exc

        # References
        object.__setattr__(self, "references", tuple(self.references))

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def activity(self) -> PillarSpec:
        return self.pillars["activity"]

    @property
    def stability(self) -> PillarSpec:
        return self.pillars["stability"]

    @property
    def cost(self) -> PillarSpec:
        return self.pillars["cost"]

    def all_required_columns(self) -> tuple[str, ...]:
        """Dataframe columns the calculator needs (descriptors + guards
        across all pillars). Used by the calculator for input-frame
        validation. Uncertainty σ columns are not included; see
        ``all_uncertainty_columns``."""
        cols: set[str] = set()
        for pillar in self.pillars.values():
            cols.update(pillar.required_columns())
        return tuple(sorted(cols))

    def all_uncertainty_columns(self) -> tuple[str, ...]:
        """All σ-column names referenced across the three pillars. Used by
        :class:`SensitivityAnalyzer` for uncertainty bootstrap."""
        cols: set[str] = set()
        for pillar in self.pillars.values():
            cols.update(pillar.uncertainty_columns())
        return tuple(sorted(cols))

    def with_weights(self, w_A: float, w_S: float, w_C: float) -> ReactionConfig:
        """Return a copy of this config with new top-level pillar weights.

        Convenience for sensitivity analysis (sweeping weights without
        rebuilding the pillars).
        """
        return replace(self, default_weights=(w_A, w_S, w_C))

    def with_pillar(self, name: str, pillar: PillarSpec) -> ReactionConfig:
        """Return a copy of this config with one pillar replaced.

        Use this to swap a single descriptor - e.g. trading a γ-based
        stability pillar for a Pourbaix-based one without rebuilding
        the activity and cost pillars:

        >>> from ascicat.reactions._common import bulk_pourbaix_descriptor
        >>> stability = PillarSpec(
        ...     name="stability",
        ...     descriptors=(bulk_pourbaix_descriptor(U_op_V_RHE=0, pH_op=0,
        ...                                            column="decomp_pH0_V0"),),
        ... )
        >>> cfg_pourbaix = cfg_gamma.with_pillar("stability", stability)
        """
        if name not in PILLAR_NAMES:
            raise ValueError(
                f"unknown pillar name {name!r}; expected one of {PILLAR_NAMES}"
            )
        if pillar.name != name:
            raise ValueError(
                f"pillar.name {pillar.name!r} does not match target slot {name!r}"
            )
        new_pillars = {**self.pillars, name: pillar}
        return replace(self, pillars=new_pillars)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "pathway": self.pathway,
            "equilibrium_potential": self.equilibrium_potential,
            "operating_conditions": dict(self.operating_conditions),
            "pillars": {k: self.pillars[k].to_dict() for k in PILLAR_NAMES},
            "default_weights": list(self.default_weights),
            "description": self.description,
            "references": list(self.references),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ReactionConfig:
        if "name" not in d or "pillars" not in d:
            raise KeyError(
                "ReactionConfig.from_dict requires at least 'name' and 'pillars'"
            )
        return cls(
            name=d["name"],
            pathway=d.get("pathway"),
            equilibrium_potential=float(d.get("equilibrium_potential", 0.0)),
            operating_conditions=dict(d.get("operating_conditions", {})),
            pillars={
                k: PillarSpec.from_dict(d["pillars"][k]) for k in PILLAR_NAMES
            },
            default_weights=tuple(
                d.get("default_weights", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))
            ),
            description=d.get("description", ""),
            references=tuple(d.get("references", ())),
        )

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_json(cls, s: str) -> ReactionConfig:
        return cls.from_dict(json.loads(s))

    def to_yaml(self) -> str:
        return yaml.safe_dump(
            self.to_dict(), sort_keys=False, default_flow_style=False, indent=2
        )

    @classmethod
    def from_yaml(cls, s: str) -> ReactionConfig:
        return cls.from_dict(yaml.safe_load(s))
