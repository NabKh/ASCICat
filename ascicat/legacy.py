"""Legacy single-descriptor adapter.

The function :func:`upgrade_legacy_config` takes a legacy single-descriptor config (or any
duck-typed object with the same attributes) and returns a fully-validated
:class:`ReactionConfig` whose scorers implement the published legacy
single-descriptor formulae (linear volcano, inverse-linear surface energy, log
cost). The tests check agreement with those formulae to 1e-12; they do not run
the legacy code itself, which is not part of this repository.

Why this exists
---------------
legacy single-descriptor ASCICat's ``calculator.py`` hardcodes three things:

1. The column names ``DFT_ads_E``, ``surface_energy``, ``Cost``.
2. The scoring shapes (linear/Gaussian volcano on activity,
   inverse-linear on γ, log on cost).
3. The single-descriptor-per-pillar assumption.

ASCICat lifts all three into pluggable descriptors. This adapter makes the
transition non-breaking: a user with legacy code can call :class:`ASCICalculator`
on an upgraded config and get identical numerical output, then incrementally
add more descriptors as needed.

Equivalence map (verified in tests)
-----------------------------------
+--------------------------+-------------------------------+
| legacy scoring               | ScoringRegistry entry      |
+==========================+===============================+
| linear volcano on ΔE     | ``volcano_linear``            |
+--------------------------+-------------------------------+
| Gaussian volcano on ΔE   | ``volcano_gaussian``          |
+--------------------------+-------------------------------+
| inverse-linear on γ      | ``inverse_linear``            |
+--------------------------+-------------------------------+
| log normalize on $/kg    | ``lower_is_better_log``       |
+--------------------------+-------------------------------+
"""

from __future__ import annotations

import warnings
from typing import Any

from ascicat.spec import DescriptorSpec, PillarSpec, ReactionConfig

# Equilibrium potentials in V vs RHE for known legacy (reaction, pathway) pairs.
# Legacy single-descriptor configs do not store
# U_eq, so we look it up here. Unknown reactions default to 0.0 (with warning).
_DEFAULT_U_EQ_V_RHE: dict[tuple[str, str | None], float] = {
    ("HER", None): 0.0,
    ("HER", "H_adsorption"): 0.0,
    ("HER", "default"): 0.0,
    ("CO2RR", "CO"): -0.10,         # CO2 + 2H+ + 2e- → CO + H2O
    ("CO2RR", "CHO"): -0.10,        # CHO pathway → CH4/CH3OH (use proxy)
    ("CO2RR", "COCOH"): -0.25,      # OOH/COOH pathway → HCOOH
    ("CO2RR", None): -0.10,
    ("CO2RR", "default"): -0.10,
}


def upgrade_legacy_config(
    legacy_cfg: Any,
    *,
    activity_shape: str = "linear",
    stability_column: str = "surface_energy",
    cost_column: str = "Cost",
) -> ReactionConfig:
    """Convert a legacy single-descriptor config into a multi-descriptor ReactionConfig.

    Parameters
    ----------
    legacy_cfg : Any
        A legacy single-descriptor config instance or a duck-typed object with the
        same attributes (``name``, ``pathway``, ``activity_descriptor``,
        ``optimal_energy``, ``activity_width``, ``stability_range``,
        ``cost_range``, ``default_weights`` - others optional). the legacy package itself
        is not imported, so this works without the legacy package installed.
    activity_shape : {'linear', 'gaussian'}, optional
        Volcano shape. the legacy `score_activity` (in legacy single-descriptor code) defaults to 'linear';
        we follow that. Pass 'gaussian' if your legacy pipeline used the
        Gaussian-volcano method explicitly.
    stability_column : str, optional
        Name of the stability column in the candidate dataframe. Legacy
        single-descriptor configs hardcode ``'surface_energy'``. Override
        only if your dataframe uses a different name.
    cost_column : str, optional
        Name of the cost column. legacy configs hardcode ``'Cost'``.

    Returns
    -------
    ReactionConfig
        A 1-descriptor-per-pillar config. The activity descriptor uses
        ``volcano_linear`` (or ``volcano_gaussian``); the stability
        descriptor uses ``inverse_linear``; the cost descriptor uses
        ``lower_is_better_log``. All three reproduce the legacy scoring formulae
        exactly.

    Raises
    ------
    ValueError
        If ``activity_shape`` is not ``'linear'`` or ``'gaussian'``, or if
        the legacy config fails downstream validation (e.g. weights ≤ 0).

    Warnings
    --------
    UserWarning
        If the legacy reaction is not in our equilibrium-potential lookup
        table (U_eq defaults to 0.0).
    UserWarning
        If legacy default_weights do not sum to 1 within 1e-3 (renormalised).
    """
    if activity_shape not in {"linear", "gaussian"}:
        raise ValueError(
            f"activity_shape must be 'linear' or 'gaussian', got {activity_shape!r}"
        )

    # -- references (shared across all three descriptors) ----------------
    refs = tuple(getattr(legacy_cfg, "references", ()))

    # -- activity descriptor ---------------------------------------------
    activity_col = getattr(legacy_cfg, "activity_descriptor", "DFT_ads_E")
    activity = DescriptorSpec(
        name=activity_col,
        units="eV",
        scoring="volcano_linear" if activity_shape == "linear" else "volcano_gaussian",
        params={
            "x_star": float(legacy_cfg.optimal_energy),
            "sigma": float(legacy_cfg.activity_width),
        },
        direction="volcano",
        description=(
            f"Legacy activity descriptor on column {activity_col!r}; Sabatier "
            f"optimum {float(legacy_cfg.optimal_energy):+.3f} eV "
            f"± {float(legacy_cfg.activity_width):.3f} eV"
        ),
        references=refs,
    )

    # -- stability descriptor (inverse-linear on γ) ----------------------
    gamma_min, gamma_max = (float(x) for x in legacy_cfg.stability_range)
    stability = DescriptorSpec(
        name=stability_column,
        units="J/m^2",
        scoring="inverse_linear",
        params={"x_min": gamma_min, "x_max": gamma_max},
        direction="lower_better",
        description=(
            f"legacy stability descriptor on column {stability_column!r}; "
            f"surface energy normalized to "
            f"[{gamma_min:.2f}, {gamma_max:.2f}] J/m²"
        ),
    )

    # -- cost descriptor (log lower-is-better) ---------------------------
    cost_min, cost_max = (float(x) for x in legacy_cfg.cost_range)
    cost = DescriptorSpec(
        name=cost_column,
        units="USD/kg",
        scoring="lower_is_better_log",
        params={"x_min": cost_min, "x_max": cost_max},
        direction="lower_better",
        description=(
            f"Legacy cost descriptor on column {cost_column!r}; log-normalized "
            f"$/kg in [{cost_min:g}, {cost_max:g}]"
        ),
    )

    # -- equilibrium potential (look up; legacy configs don't carry one) -----------
    pathway = getattr(legacy_cfg, "pathway", None)
    pathway_key = pathway if pathway not in {"", "default"} else None
    key = (legacy_cfg.name, pathway_key)
    if key in _DEFAULT_U_EQ_V_RHE:
        u_eq = _DEFAULT_U_EQ_V_RHE[key]
    elif (legacy_cfg.name, None) in _DEFAULT_U_EQ_V_RHE:
        u_eq = _DEFAULT_U_EQ_V_RHE[(legacy_cfg.name, None)]
    else:
        warnings.warn(
            f"upgrade_legacy_config: no equilibrium potential known for "
            f"({legacy_cfg.name!r}, {pathway!r}); defaulting to 0.0 V vs RHE",
            stacklevel=2,
        )
        u_eq = 0.0

    # -- weights (renormalise if legacy weights don't sum to 1 cleanly) ------------
    weights = tuple(float(x) for x in legacy_cfg.default_weights)
    if abs(sum(weights) - 1.0) > 1e-3:
        warnings.warn(
            f"upgrade_legacy_config: legacy default_weights sum to "
            f"{sum(weights):.4f}, not 1.0; renormalising",
            stacklevel=2,
        )
        total = sum(weights)
        weights = tuple(w / total for w in weights)
    elif abs(sum(weights) - 1.0) > 0:
        # tolerated round-off (e.g. 0.33 + 0.33 + 0.34 = 1.00 exactly,
        # but in case of 1/3 + 1/3 + 1/3 floats), gently fix to canonical.
        total = sum(weights)
        weights = tuple(w / total for w in weights)
    if len(weights) != 3:
        raise ValueError(
            f"legacy default_weights must have 3 entries, got {len(weights)}"
        )

    # -- assemble --------------------------------------------------------
    return ReactionConfig(
        name=legacy_cfg.name,
        pathway=pathway_key,
        equilibrium_potential=u_eq,
        operating_conditions={"T_K": 298.15},
        pillars={
            "activity": PillarSpec(name="activity", descriptors=(activity,)),
            "stability": PillarSpec(name="stability", descriptors=(stability,)),
            "cost": PillarSpec(name="cost", descriptors=(cost,)),
        },
        default_weights=weights,  # type: ignore[arg-type]
        description=getattr(legacy_cfg, "description", ""),
        references=refs,
    )
