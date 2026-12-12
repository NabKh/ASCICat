"""Public descriptor builders for capabilities outside the reaction defaults.

These assemble the registered scoring functions into ready-made
:class:`~ascicat.spec.DescriptorSpec` objects for cases the built-in reaction
configs do not cover by default - currently product selectivity, which the
activity docs otherwise leave to an ad-hoc guard. They mirror the internal
builders in :mod:`ascicat.reactions._common` but are part of the public API,
since users compose them into their own configs.

References
----------
- Hansen, H. A.; Varley, J. B.; Peterson, A. A.; N{\\o}rskov, J. K.
  J. Phys. Chem. Lett. 4, 388 (2013). DOI: 10.1021/jz3021155.
  (CO vs HCOOH selectivity from the COOH*/OCHO* binding preference.)
"""

from __future__ import annotations

import pandas as pd

from ascicat.spec import DescriptorSpec


def selectivity_margin(
    df: pd.DataFrame,
    target_col: str,
    competitor_col: str,
    *,
    out_col: str = "selectivity_margin",
) -> pd.DataFrame:
    """Thermodynamic preference for the target product over a competitor.

    Returns a copy of ``df`` with ``out_col`` set to
    ``df[competitor_col] - df[target_col]``: the energetic margin by which the
    competing pathway is disfavoured. A positive margin favours the target
    product (its limiting intermediate is the more stable of the two). Score the
    result with :func:`selectivity_descriptor`.

    Both columns must hold the same quantity in the same units, oriented so
    that a *lower* value favours a branch (for example the binding free
    energies of the two branch intermediates, or limiting reaction free
    energies). For limiting potentials of reductions, where a higher
    (less negative) value is better, pass the columns with the sign reversed
    or swap target and competitor.
    """
    for col in (target_col, competitor_col):
        if col not in df.columns:
            raise KeyError(f"column {col!r} not in dataframe")
    out = df.copy()
    out[out_col] = out[competitor_col] - out[target_col]
    return out


def selectivity_descriptor(
    column: str = "selectivity_margin",
    *,
    midpoint: float = 0.0,
    width: float = 0.2,
) -> DescriptorSpec:
    """Score a selectivity margin: a more positive margin is more selective.

    Uses a logistic soft threshold at ``midpoint`` with scale ``width`` (eV), so
    a margin well above the midpoint scores near 1 and one well below scores
    near 0, without a hard cliff at the DFT-uncertain zero crossing.

    Parameters
    ----------
    column : str
        Column holding the selectivity margin (see :func:`selectivity_margin`).
    midpoint : float, optional
        Margin at which selectivity is scored 0.5, eV. Default 0 (the branch
        intermediates are degenerate).
    width : float, optional
        Logistic scale, eV; smaller is a sharper transition. Must be > 0.
    """
    return DescriptorSpec(
        name=column,
        units="eV",
        scoring="sigmoid",
        params={"x0": midpoint, "k": width, "direction": "higher_better"},
        direction="higher_better",
        description=(
            "Product-selectivity margin (competitor minus target intermediate "
            "energy); positive favours the target. Logistic soft threshold at "
            f"{midpoint:g} eV, width {width:g} eV."
        ),
        references=("Hansen, H. A. et al. J. Phys. Chem. Lett. 4, 388 (2013)",),
    )


def synthesizability_descriptor(
    column: str,
    *,
    kind: str = "score",
    x_min: float | None = None,
    x_max: float | None = None,
) -> DescriptorSpec:
    """Score how likely a candidate is to be made, from a user-supplied column.

    Screening that ignores synthesizability nominates materials no one can
    make. ASCICat does not predict synthesizability - the value comes from your
    data - but it scores it consistently in two common conventions:

    - ``kind='score'``: a synthesizability probability in [0, 1] (e.g. from an
      ML synthesizability model); higher is better. Range defaults to [0, 1].
    - ``kind='e_hull'``: the energy above the convex hull in eV/atom; lower is
      better. Range defaults to [0, 0.1], the empirical metastability scale
      below which most observed inorganic polymorphs fall (Sun et al. 2016).

    The value must be supplied by the caller; this builder only fixes the
    scoring convention and units.
    """
    if kind == "score":
        lo = 0.0 if x_min is None else x_min
        hi = 1.0 if x_max is None else x_max
        return DescriptorSpec(
            name=column,
            units="probability",
            scoring="higher_is_better_linear",
            params={"x_min": lo, "x_max": hi},
            direction="higher_better",
            description=(
                "Synthesizability probability in [0, 1] (e.g. ML-predicted); "
                "higher is more likely to be experimentally realisable."
            ),
        )
    if kind == "e_hull":
        lo = 0.0 if x_min is None else x_min
        hi = 0.1 if x_max is None else x_max
        return DescriptorSpec(
            name=column,
            units="eV/atom",
            scoring="lower_is_better_linear",
            params={"x_min": lo, "x_max": hi},
            direction="lower_better",
            description=(
                "Energy above the convex hull (eV/atom) as a synthesizability "
                f"proxy; lower is better. Scored on [{lo:g}, {hi:g}], the "
                "empirical metastability scale (Sun et al. 2016)."
            ),
            references=("Sun, W. et al. Sci. Adv. 2, e1600225 (2016)",),
        )
    raise ValueError(f"kind must be 'score' or 'e_hull', got {kind!r}")


def faradaic_efficiency_descriptor(
    column: str = "FE",
    *,
    x_min: float = 0.0,
    x_max: float = 1.0,
) -> DescriptorSpec:
    """Faradaic efficiency for the target product: higher is better, on [0, 1].

    The experimental counterpart to :func:`selectivity_descriptor`: the measured
    fraction of charge that produces the desired product. Linear by default
    because FE is already a normalised fraction.

    .. warning::
       The default range is a **fraction** ``[0, 1]``. If your data are
       *percentages* (0-100), any value above 1 saturates to a score of 1.0
       and the descriptor stops discriminating. Either convert to fractions or
       pass ``x_max=100`` (and ``x_min=0``) to score on the percent scale.
    """
    return DescriptorSpec(
        name=column,
        units="fraction",
        scoring="higher_is_better_linear",
        params={"x_min": x_min, "x_max": x_max},
        direction="higher_better",
        description=(
            "Faradaic efficiency for the target product, fraction in [0, 1]; "
            "higher is more selective."
        ),
    )
