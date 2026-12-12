"""HHI computer - Herfindahl-Hirschman Index from country production shares.

Definition
----------
``HHI = Σ s_i² × 10000`` where ``s_i`` is country *i*'s production share
*as a fraction in [0, 1]*. Equivalently, ``HHI = Σ p_i²`` if shares are
expressed in percent (range 0-100). HHI ranges 0 (perfectly diffuse) to
10000 (monopoly).

Interpretation tiers (2010 U.S. DOJ/FTC Horizontal Merger Guidelines;
HHI applied to element supply as in Gaultois et al. 2013):
- HHI < 1500  - unconcentrated (low risk)
- 1500-2500   - moderately concentrated
- HHI ≥ 2500  - highly concentrated (high risk)

Values from the bundled shares (the "Other" share split over 30 virtual
producers, see :func:`hhi_from_shares`; this choice matters, e.g. Au is 553
with 30 and 3268 with 1):
- Pt 5251, Pd 2960, Rh 6719, Ir 7315, Ru 6573
- Co 5059, Ga 9605, W 6589
- Cu 1013, Au 553 (below the first threshold)

Functions
---------
:func:`hhi_from_shares` - direct calculation from a shares dict.
:func:`hhi` - lookup an element via ``country_shares_2026.yaml``.
:func:`hhi_table` - return all elements with their HHI.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import yaml

_SHARES_FILE = Path(__file__).parent / "country_shares_2026.yaml"


_OTHER_KEYS = frozenset(
    {"Other", "Others", "Rest", "Rest of world", "ROW", "rest_of_world"}
)
"""Keys treated as a lumped 'remaining small producers' bucket. The
``hhi_from_shares`` redistributor splits this lump across
``n_other_countries`` equal-share virtual producers so it does not
artificially inflate HHI."""


def hhi_from_shares(
    shares: Mapping[str, float | int | bool],
    *,
    n_other_countries: int = 30,
) -> float:
    """Compute HHI from a mapping of country → production share.

    Accepts shares as fractions (sum ≤ 1) or percentages (sum ≈ 100); the
    function normalises to percentages so the returned HHI sits on the
    canonical 0–10 000 scale.

    "Other" lump handling
    ---------------------
    Real USGS production tables list the top 5–10 producers explicitly
    and lump the remainder into "Other". Treating that lump as a single
    block would inflate HHI for diversified commodities like gold (HHI
    ≈ 3000 vs. realistic ~600). The standard fix is to redistribute the
    "Other" share across an estimated number of small producers; we
    default to 30, which yields realistic HHIs for the major USGS
    commodities. Override per-call if the documented "Other" composition
    suggests a different number.

    Parameters
    ----------
    shares : Mapping[str, float]
        Country → share.
    n_other_countries : int, optional
        Number of equal-share virtual producers used to redistribute
        any "Other" / "Rest of world" lump. Default 30. Set to 1 to
        treat "Other" as a single block (inflates HHI; not recommended).

    Returns
    -------
    float
        HHI ∈ [0, 10000].

    Raises
    ------
    ValueError
        If no numeric shares are supplied or shares sum to ≤ 0.
    """
    if n_other_countries < 1:
        raise ValueError(
            f"n_other_countries must be ≥ 1, got {n_other_countries}"
        )

    numeric_shares: dict[str, float] = {}
    other_share = 0.0
    for k, v in shares.items():
        if not isinstance(v, int | float) or isinstance(v, bool):
            continue
        if k in _OTHER_KEYS:
            other_share += float(v)
        else:
            numeric_shares[k] = float(v)

    if not numeric_shares and other_share == 0:
        raise ValueError("no numeric country shares supplied")

    total = sum(numeric_shares.values()) + other_share
    if total <= 0:
        raise ValueError(f"share total must be > 0, got {total}")

    scale = 100.0 / total  # normalise so percentages sum to 100
    hhi = sum((s * scale) ** 2 for s in numeric_shares.values())

    if other_share > 0:
        other_per_country = other_share * scale / n_other_countries
        hhi += n_other_countries * (other_per_country**2)

    return hhi


@lru_cache(maxsize=1)
def _load_country_shares() -> dict[str, dict[str, float | bool]]:
    with _SHARES_FILE.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["shares"]


def hhi(element: str) -> float:
    """Compute HHI for an element by looking up shares in the bundled YAML.

    Parameters
    ----------
    element : str
        Element symbol (case-sensitive - use canonical capitalisation,
        e.g. ``'Pt'``, ``'Cu'``, ``'Nd'``).

    Returns
    -------
    float
        HHI ∈ [0, 10000].

    Raises
    ------
    KeyError
        If the element is not in the bundled country-shares dataset.
    """
    shares_data = _load_country_shares()
    if element not in shares_data:
        raise KeyError(
            f"element {element!r} not in country-shares dataset; "
            f"known: {sorted(shares_data.keys())}"
        )
    return hhi_from_shares(shares_data[element])


def hhi_table() -> dict[str, float]:
    """Return ``{element: HHI}`` for every element in the bundled dataset."""
    shares_data = _load_country_shares()
    return {el: hhi_from_shares(s) for el, s in shares_data.items()}
