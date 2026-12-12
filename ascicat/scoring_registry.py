"""ScoringRegistry - named scoring functions for ASCICat.

Each scoring function maps a numeric column to a [0, 1] score array, where 1
means "perfect" along that axis. Scoring functions are vectorized numpy
callables registered by string key so a ``DescriptorSpec`` can refer to them
declaratively (no code path hardcoding a particular shape).

Conventions
-----------
1. Signature: ``fn(values: ndarray, params: dict) -> ndarray``.
   ``values`` is 1D; output has the same shape and dtype float.
2. Output is clipped to [0, 1].
3. **NaN policy**: NaN inputs propagate to NaN outputs. The calculator
   pipeline decides what to do with NaN-scored rows (drop, warn, or use a
   per-pillar fallback). Scoring functions never silently impute.
4. Domain errors (e.g. log of a non-positive number) become NaN, not
   exceptions.
5. Configuration errors (missing params, invalid shape, sigma ≤ 0) raise
   ``ValueError`` / ``KeyError`` immediately - these are user mistakes, not
   data anomalies.

Usage
-----
    >>> from ascicat.scoring_registry import ScoringRegistry
    >>> fn = ScoringRegistry.get("volcano_linear")
    >>> import numpy as np
    >>> fn(np.array([-0.3, 0.0, 0.3]), {"x_star": 0.0, "sigma": 0.15})
    array([0., 1., 0.])

The 12 registered scorers
-------------------------
volcano_linear, volcano_gaussian, volcano_log
    Sabatier-style activity volcanoes around an optimum descriptor value.
lower_is_better_linear, lower_is_better_log
    Linear / log lower-is-better between [x_min, x_max] (e.g. η, $/kg).
higher_is_better_linear, higher_is_better_log
    Linear / log higher-is-better (e.g. abundance, S-number, production rate).
pourbaix_step
    Soft step on bulk-Pourbaix decomposition energy ΔG_pbx.
sigmoid
    Smooth threshold via logistic; either lower- or higher-better.
binned
    Piecewise-constant lookup (e.g. HHI tiers, DOE criticality tiers).
binary_guard
    Pass/fail by predicate (``>=``, ``<=``, ``==``, ...).
inverse_linear
    legacy alias for ``lower_is_better_linear``.

References for the underlying scoring shapes are listed inline in each
function's docstring.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.special import expit

ScoringFunction = Callable[[np.ndarray, dict[str, Any]], np.ndarray]


class _Registry:
    """Internal scoring-function registry. A module-level singleton
    ``ScoringRegistry`` is exposed as the public API."""

    def __init__(self) -> None:
        self._fns: dict[str, ScoringFunction] = {}

    def register(self, name: str) -> Callable[[ScoringFunction], ScoringFunction]:
        def deco(fn: ScoringFunction) -> ScoringFunction:
            if name in self._fns:
                raise ValueError(f"scorer {name!r} already registered")
            self._fns[name] = fn
            return fn

        return deco

    def get(self, name: str) -> ScoringFunction:
        if name not in self._fns:
            raise KeyError(
                f"unknown scorer {name!r}; registered: {sorted(self._fns)}"
            )
        return self._fns[name]

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._fns))

    def __contains__(self, name: str) -> bool:
        return name in self._fns


ScoringRegistry = _Registry()


# ---------- internal helpers (not registered) ----------


def _to_array(values: Any) -> np.ndarray:
    """Coerce input to a 1D float64 ndarray."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"expected a 1-D array, got shape {arr.shape}")
    return arr


def _require(params: dict[str, Any], *keys: str) -> tuple:
    missing = [k for k in keys if k not in params]
    if missing:
        raise KeyError(f"missing required scorer params: {missing}")
    return tuple(params[k] for k in keys)


def _safe_log10(values: np.ndarray) -> np.ndarray:
    """log10 that returns NaN for x <= 0 (no warnings)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(values > 0, np.log10(np.where(values > 0, values, 1.0)), np.nan)


# ---------- volcano family ----------


@ScoringRegistry.register("volcano_linear")
def volcano_linear(values: Any, params: dict[str, Any]) -> np.ndarray:
    """Triangular Sabatier volcano around an optimum.

    .. math:: S(x) = \\max\\left(0,\\, 1 - |x - x^*| / \\sigma\\right)

    Parameters
    ----------
    x_star : float
        Volcano apex (same units as ``values``).
    sigma : float
        Half-width at zero score (must be > 0).

    Used for
    --------
    ΔE_ads or ΔG_ads with a single Sabatier optimum (HER ΔG_H ≈ 0,
    ORR ΔG_OH apex ≈ 0.92 eV, above the ≈ 0.82 eV of Pt(111), which binds
    OH about 0.1 eV too strongly; see ``reactions.orr`` - etc.).

    References
    ----------
    Sabatier, P. *La Catalyse en Chimie Organique* (1920).
    Greeley et al. *Nat. Mater.* 5, 909 (2006). DOI: 10.1038/nmat1752.
    """
    x = _to_array(values)
    x_star, sigma = _require(params, "x_star", "sigma")
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    s = 1.0 - np.abs(x - x_star) / sigma
    return np.clip(s, 0.0, 1.0)


@ScoringRegistry.register("volcano_gaussian")
def volcano_gaussian(values: Any, params: dict[str, Any]) -> np.ndarray:
    """Gaussian Sabatier volcano around an optimum.

    .. math:: S(x) = \\exp\\left(-(x - x^*)^2 / (2\\sigma^2)\\right)

    Parameters
    ----------
    x_star : float
        Volcano apex (same units as ``values``).
    sigma : float
        Standard deviation; sets curvature at the apex (must be > 0).

    Used for
    --------
    Same as ``volcano_linear`` but with smoother apex / fatter tails. Some
    DFT-error analyses prefer Gaussian since it naturally couples to a
    ``sigma`` interpretable as DFT uncertainty.
    """
    x = _to_array(values)
    x_star, sigma = _require(params, "x_star", "sigma")
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    return np.clip(np.exp(-((x - x_star) ** 2) / (2.0 * sigma**2)), 0.0, 1.0)


@ScoringRegistry.register("volcano_log")
def volcano_log(values: Any, params: dict[str, Any]) -> np.ndarray:
    """Volcano on log10(x). For multi-decade scales (i₀, TOF).

    .. math:: S(x) = f(\\log_{10} x; \\log_{10} x^*, \\sigma)

    where ``f`` is Gaussian (default) or triangular when ``shape='linear'``.

    Parameters
    ----------
    x_star : float
        Volcano apex in original (linear) units; must be > 0.
    sigma : float
        Width in log10 units (e.g. sigma=1 means one decade per σ).
    shape : {'gaussian', 'linear'}, optional
        Default 'gaussian'.

    Used for
    --------
    Exchange-current density log(i₀) (Nørskov et al. 2005, JES 152, J23),
    turnover frequency from the energy-span model (Kozuch-Shaik 2011,
    Acc. Chem. Res. 44, 101).

    Notes
    -----
    Non-positive values yield NaN scores (log undefined).
    """
    x = _to_array(values)
    x_star, sigma = _require(params, "x_star", "sigma")
    shape = params.get("shape", "gaussian")
    if x_star <= 0:
        raise ValueError(f"x_star must be > 0 in log space, got {x_star}")
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")

    log_x = _safe_log10(x)
    log_xstar = np.log10(x_star)

    if shape == "gaussian":
        return np.clip(
            np.exp(-((log_x - log_xstar) ** 2) / (2.0 * sigma**2)), 0.0, 1.0
        )
    if shape == "linear":
        return np.clip(1.0 - np.abs(log_x - log_xstar) / sigma, 0.0, 1.0)
    raise ValueError(f"shape must be 'gaussian' or 'linear', got {shape!r}")


# ---------- monotone families ----------


@ScoringRegistry.register("lower_is_better_linear")
def lower_is_better_linear(values: Any, params: dict[str, Any]) -> np.ndarray:
    """Linear lower-is-better between [x_min, x_max].

    .. math:: S(x) = 1 - \\frac{x - x_\\min}{x_\\max - x_\\min}

    Clipped to [0, 1]; values ≤ x_min map to 1, values ≥ x_max map to 0.

    Parameters
    ----------
    x_min : float
        Best value (score 1).
    x_max : float
        Worst value (score 0).

    Used for
    --------
    Theoretical overpotential η_theo (Man-Rossmeisl 2011), limiting-potential
    distance ``|U_eq - U_L|``, S-number complement, etc.
    """
    x = _to_array(values)
    x_min, x_max = _require(params, "x_min", "x_max")
    if x_max <= x_min:
        raise ValueError(f"x_max ({x_max}) must be > x_min ({x_min})")
    return np.clip(1.0 - (x - x_min) / (x_max - x_min), 0.0, 1.0)


@ScoringRegistry.register("lower_is_better_log")
def lower_is_better_log(values: Any, params: dict[str, Any]) -> np.ndarray:
    """Log-scale lower-is-better between [x_min, x_max].

    .. math:: S(x) = 1 - \\frac{\\log_{10} x - \\log_{10} x_\\min}
                                 {\\log_{10} x_\\max - \\log_{10} x_\\min}

    Parameters
    ----------
    x_min, x_max : float
        Both must be > 0; x_max > x_min.

    Used for
    --------
    Material price ($/kg) - standard single-descriptor default. Also $/mol, $/m²_ECSA,
    embodied CO₂. Multi-decade spans where linear scoring would saturate.

    Notes
    -----
    Non-positive ``values`` produce NaN scores.
    """
    x = _to_array(values)
    x_min, x_max = _require(params, "x_min", "x_max")
    if x_min <= 0 or x_max <= 0:
        raise ValueError("x_min and x_max must be > 0 for log scoring")
    if x_max <= x_min:
        raise ValueError(f"x_max ({x_max}) must be > x_min ({x_min})")
    log_x = _safe_log10(x)
    log_min = np.log10(x_min)
    log_max = np.log10(x_max)
    return np.clip(1.0 - (log_x - log_min) / (log_max - log_min), 0.0, 1.0)


@ScoringRegistry.register("higher_is_better_linear")
def higher_is_better_linear(values: Any, params: dict[str, Any]) -> np.ndarray:
    """Linear higher-is-better between [x_min, x_max].

    .. math:: S(x) = \\frac{x - x_\\min}{x_\\max - x_\\min}

    Used for
    --------
    Vacancy-formation energy E_vac, recyclability percentage.
    """
    x = _to_array(values)
    x_min, x_max = _require(params, "x_min", "x_max")
    if x_max <= x_min:
        raise ValueError(f"x_max ({x_max}) must be > x_min ({x_min})")
    return np.clip((x - x_min) / (x_max - x_min), 0.0, 1.0)


@ScoringRegistry.register("higher_is_better_log")
def higher_is_better_log(values: Any, params: dict[str, Any]) -> np.ndarray:
    """Log-scale higher-is-better between [x_min, x_max].

    Used for
    --------
    Cherevko-Mayrhofer S-number (Nat. Catal. 1, 508 (2018)) - typical good
    OER catalysts have S ∈ [10⁵, 10⁷]; log scaling is essential.
    Annual production rate (mol/yr) - Vesborg-Jaramillo terawatt argument.
    Crustal abundance (ppm) - spans 6+ decades.

    Notes
    -----
    Non-positive ``values`` produce NaN scores.
    """
    x = _to_array(values)
    x_min, x_max = _require(params, "x_min", "x_max")
    if x_min <= 0 or x_max <= 0:
        raise ValueError("x_min and x_max must be > 0 for log scoring")
    if x_max <= x_min:
        raise ValueError(f"x_max ({x_max}) must be > x_min ({x_min})")
    log_x = _safe_log10(x)
    log_min = np.log10(x_min)
    log_max = np.log10(x_max)
    return np.clip((log_x - log_min) / (log_max - log_min), 0.0, 1.0)


# ---------- electrochemistry-specific ----------


@ScoringRegistry.register("pourbaix_step")
def pourbaix_step(values: Any, params: dict[str, Any]) -> np.ndarray:
    """Soft electrochemical-stability step on bulk Pourbaix energy.

    .. math:: S(\\Delta G_{\\rm pbx}) = \\exp\\left(
                  -\\max(0, \\Delta G_{\\rm pbx}) / \\tau\\right)

    ``ΔG_pbx ≤ 0`` ⇒ S = 1 (the solid is the lowest-free-energy phase at
    the operating (U, pH)). ``ΔG_pbx > 0`` ⇒ exponential decay with
    timescale ``tau`` to soften the binary cliff (DFT error, kinetic
    passivation).

    Parameters
    ----------
    tau : float
        Decay scale in eV/atom (ASCICat default 0.05). The soft step is an
        ASCICat construction, not a literature convention: τ is a design
        choice and should be reported with any result.

    Used for
    --------
    Bulk-Pourbaix decomposition energy at operating (U_op, pH_op);
    Materials Project Pourbaix module output.

    References
    ----------
    Persson, K. A. et al. *Phys. Rev. B* **85**, 235438 (2012).
        DOI: 10.1103/PhysRevB.85.235438.
    Singh, A. K. et al. *Chem. Mater.* **29**, 10159 (2017).
        DOI: 10.1021/acs.chemmater.7b03980.
    """
    x = _to_array(values)
    (tau,) = _require(params, "tau")
    if tau <= 0:
        raise ValueError(f"tau must be > 0, got {tau}")
    return np.clip(np.exp(-np.maximum(0.0, x) / tau), 0.0, 1.0)


# ---------- general-purpose ----------


@ScoringRegistry.register("sigmoid")
def sigmoid(values: Any, params: dict[str, Any]) -> np.ndarray:
    """Smooth threshold via the logistic function.

    Direction = ``'lower_better'`` (default):

    .. math:: S(x) = \\sigma(-(x - x_0)/k) = \\frac{1}{1 + e^{(x-x_0)/k}}

    Direction = ``'higher_better'``:

    .. math:: S(x) = \\sigma((x - x_0)/k) = \\frac{1}{1 + e^{-(x-x_0)/k}}

    Parameters
    ----------
    x0 : float
        Mid-point of the transition (S = 0.5 at x = x0).
    k : float
        Width in input units; smaller k = sharper transition. Must be > 0.
    direction : {'lower_better', 'higher_better'}, optional
        Default 'lower_better'.

    Used for
    --------
    Generic threshold scoring with a softening width - useful when you have
    a target value (e.g. η_target = 0.3 V) and want to penalise candidates
    above it without a hard cliff.

    Notes
    -----
    Implementation uses ``scipy.special.expit`` for numerical stability;
    extreme inputs (``|z|`` ≫ 1) do not overflow.
    """
    x = _to_array(values)
    x0, k = _require(params, "x0", "k")
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    direction = params.get("direction", "lower_better")
    z = (x - x0) / k
    if direction == "lower_better":
        return np.clip(expit(-z), 0.0, 1.0)
    if direction == "higher_better":
        return np.clip(expit(z), 0.0, 1.0)
    raise ValueError(
        f"direction must be 'lower_better' or 'higher_better', got {direction!r}"
    )


@ScoringRegistry.register("binned")
def binned(values: Any, params: dict[str, Any]) -> np.ndarray:
    """Piecewise-constant lookup.

    ``bins`` is a list of ``(upper_bound, score)`` pairs sorted strictly by
    increasing ``upper_bound``. A value ``x`` receives the score of the
    first bin whose ``upper_bound ≥ x``. Values above all upper bounds
    receive ``params['default']`` (default 0.0).

    Parameters
    ----------
    bins : list[tuple[float, float]]
        Non-empty, strictly sorted by upper_bound.
    default : float, optional
        Score for values above the last upper_bound. Default 0.0.

    Used for
    --------
    HHI supply-concentration tiers (e.g. ``[(1500, 1.0), (2500, 0.5)]``,
    default 0.0 for HHI > 2500 = highly concentrated). Critical-mineral
    tier mappings (DOE near-/mid-/long-term).

    Examples
    --------
    >>> bins = [(1500, 1.0), (2500, 0.5)]
    >>> binned(np.array([1000, 2000, 3000]), {"bins": bins, "default": 0.0})
    array([1. , 0.5, 0. ])
    """
    x = _to_array(values)
    (bins,) = _require(params, "bins")
    default = float(params.get("default", 0.0))
    if not bins:
        raise ValueError("bins must be non-empty")
    uppers = [u for u, _ in bins]
    if any(u2 <= u1 for u1, u2 in zip(uppers, uppers[1:], strict=False)):
        raise ValueError("bins must be sorted by strictly increasing upper_bound")

    out = np.full_like(x, fill_value=default, dtype=float)
    # Iterate from largest upper_bound to smallest so lower-tier bins
    # overwrite higher-tier ones at the boundary.
    for upper, score in reversed(bins):
        out = np.where(x <= upper, float(score), out)
    out = np.where(np.isnan(x), np.nan, out)
    return np.clip(out, 0.0, 1.0)


@ScoringRegistry.register("binary_guard")
def binary_guard(values: Any, params: dict[str, Any]) -> np.ndarray:
    """Pass/fail guard from a comparison predicate.

    Parameters
    ----------
    predicate : {'>=', '>', '<=', '<', '==', '!='}
    threshold : float
    passes_score : float, optional
        Score returned when the predicate holds. Default 1.0.
    fails_score : float, optional
        Score returned when the predicate fails. Default 0.0.

    Used for
    --------
    "Must survive" stability cuts (ΔG_pbx ≤ 0 hard guard), critical-mineral
    binary flags (is_critical == 1 → fails), composition rules.

    Notes
    -----
    Most natural use is as a multiplicative guard in ``PillarSpec.guards``;
    can also be a regular descriptor with passes_score = 1, fails_score = 0.
    """
    x = _to_array(values)
    pred, thresh = _require(params, "predicate", "threshold")
    passes_score = float(params.get("passes_score", 1.0))
    fails_score = float(params.get("fails_score", 0.0))
    if not 0.0 <= passes_score <= 1.0:
        raise ValueError(f"passes_score must be in [0, 1], got {passes_score}")
    if not 0.0 <= fails_score <= 1.0:
        raise ValueError(f"fails_score must be in [0, 1], got {fails_score}")

    ops = {
        ">=": np.greater_equal,
        ">": np.greater,
        "<=": np.less_equal,
        "<": np.less,
        "==": np.equal,
        "!=": np.not_equal,
    }
    if pred not in ops:
        raise ValueError(f"predicate must be one of {list(ops)}, got {pred!r}")

    with np.errstate(invalid="ignore"):
        mask = ops[pred](x, float(thresh))
    out = np.where(mask, passes_score, fails_score)
    out = np.where(np.isnan(x), np.nan, out)
    # Output is already in [0, 1]: it only ever takes the values passes_score
    # or fails_score, both validated above to lie in [0, 1] (NaN passes through).
    return out


# ---------- legacy alias ----------


@ScoringRegistry.register("inverse_linear")
def inverse_linear(values: Any, params: dict[str, Any]) -> np.ndarray:
    """legacy alias for ``lower_is_better_linear``.

    .. math:: S(x) = (x_\\max - x) / (x_\\max - x_\\min)

    Parameters
    ----------
    x_min, x_max : float

    Used for
    --------
    Standard single-descriptor surface-energy γ scoring (J/m²).
    """
    x = _to_array(values)
    x_min, x_max = _require(params, "x_min", "x_max")
    if x_max <= x_min:
        raise ValueError(f"x_max ({x_max}) must be > x_min ({x_min})")
    return np.clip((x_max - x) / (x_max - x_min), 0.0, 1.0)
