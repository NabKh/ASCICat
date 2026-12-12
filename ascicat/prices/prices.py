"""Element prices, criticality, and convenience lookups.

Three functions read the bundled YAML files:

- :func:`get_price` - element price in USD/kg (USGS MCS 2025 snapshot, 2024 estimates).
- :func:`is_us_critical` - US 2025 Final List of Critical Minerals.
- :func:`is_eu_crm` - EU CRM 2023 list.

Plus a vectorised :func:`enrich_dataframe` helper that adds a standard
set of price / HHI / criticality columns to a candidate dataframe so the
built-in reaction defaults run without extra setup.

Refresh policy
--------------
The bundled YAML files are *snapshots*. To refresh:

1. Update the YAML values by hand from the new USGS Mineral Commodity
   Summaries, recording the source of every changed value in the file
   (``fetch_usgs.py`` is a documented stub, not an automated pipeline).
2. Inspect the diff and commit the updated YAML.

For paper figures, record the YAML's ``snapshot_year`` (read at runtime)
alongside the analysis so reviewers know which snapshot you used.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

_PRICES_FILE = Path(__file__).parent / "element_prices_2026.yaml"
_CRITICAL_FILE = Path(__file__).parent / "critical_minerals.yaml"


@lru_cache(maxsize=1)
def _load_prices() -> dict[str, Any]:
    with _PRICES_FILE.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def _load_critical() -> dict[str, Any]:
    with _CRITICAL_FILE.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Public lookup API
# ---------------------------------------------------------------------------


def get_price(element: str) -> float:
    """Return USD/kg for ``element`` (snapshot year per ``snapshot_year``).

    Raises
    ------
    KeyError
        If the element is not in the bundled price table.
    """
    data = _load_prices()
    prices = data["prices"]
    if element not in prices:
        raise KeyError(
            f"element {element!r} not in price table; "
            f"known: {sorted(prices.keys())}"
        )
    return float(prices[element])


def get_snapshot_year() -> int:
    """Year of the bundled price snapshot."""
    return int(_load_prices()["snapshot_year"])


def is_us_critical(element: str) -> bool:
    """Whether ``element`` is on the US 2025 Final List of Critical Minerals.

    Returns ``False`` for elements not present in the table. Note that
    :func:`enrich_dataframe` does *not* use this default: there an element
    missing from the table gives NaN, so an unknown constituent never
    passes a critical-mineral guard silently. Use
    :func:`get_critical_table` to introspect coverage.
    """
    data = _load_critical()["elements"]
    if element not in data:
        return False
    return bool(data[element].get("us_critical_2025", False))


def is_eu_crm(element: str) -> bool:
    """Whether ``element`` is on the EU critical raw materials list (Regulation
    (EU) 2024/1252, Annex II; the 2023 list). Unknown elements give ``False``."""
    data = _load_critical()["elements"]
    if element not in data:
        return False
    return bool(data[element].get("eu_crm_2023", False))


def get_price_table() -> dict[str, float]:
    """Return ``{element: USD/kg}`` for the entire bundled snapshot."""
    return dict(_load_prices()["prices"])


def get_critical_table() -> dict[str, dict[str, bool]]:
    """Return ``{element: {us_critical_2025: bool, eu_crm_2023: bool}}``."""
    return {
        el: {
            "us_critical_2025": bool(flags.get("us_critical_2025", False)),
            "eu_crm_2023": bool(flags.get("eu_crm_2023", False)),
        }
        for el, flags in _load_critical()["elements"].items()
    }


# ---------------------------------------------------------------------------
# Dataframe enrichment
# ---------------------------------------------------------------------------


def enrich_dataframe(
    df: pd.DataFrame,
    *,
    element_column: str = "element",
    composition_column: str | None = None,
    add_price: bool = True,
    add_hhi: bool = True,
    add_us_critical: bool = True,
    add_eu_crm: bool = False,
    price_column: str = "cost_USD_per_kg",
    hhi_column: str = "HHI",
    us_critical_column: str = "is_us_critical_2025",
    eu_crm_column: str = "is_eu_crm_2023",
    price_basis: str = "mass",
    hhi_rule: str = "max",
    zero_cost_elements: tuple[str, ...] = ("H", "N", "O"),
    on_missing: str = "nan",
) -> pd.DataFrame:
    """Add price / HHI / criticality columns to a candidate dataframe.

    Each row's composition is read from ``composition_column`` (or, if that
    is not given, ``element_column``). A single element symbol (``"Pt"``)
    and a formula (``"Cu3Pt"``, ``"Co(BiO3)2"``, ``"Pt-0.5-Au-0.5"``) are
    both accepted; see :mod:`ascicat.prices.composition` for the rules.

    Parameters
    ----------
    df : pandas.DataFrame
        Candidate dataframe with one row per catalyst.
    element_column : str, optional
        Column holding an element symbol or a composition string.
    composition_column : str, optional
        Alias that takes precedence over ``element_column`` when given.
    add_price, add_hhi, add_us_critical, add_eu_crm : bool, optional
        Toggle individual enrichments.
    price_column, hhi_column, us_critical_column, eu_crm_column : str, optional
        Output column names.
    price_basis : {'mass', 'atomic'}, optional
        Weighting of element prices. ``'mass'`` (default) is correct for a
        price per kilogram; ``'atomic'`` only reproduces older analyses.
    hhi_rule : {'max', 'mass_weighted'}, optional
        Aggregation of element HHIs (default: the most concentrated input).
    zero_cost_elements : tuple of str, optional
        Elements that carry mass but no price and are ignored for HHI and
        criticality (default H, N, O).
    on_missing : {'nan', 'raise'}, optional
        Behaviour when a composition cannot be parsed or a constituent is
        missing from a table. ``'nan'`` (default) writes NaN, never a silent
        0 or "not critical"; ``'raise'`` raises ``KeyError`` or ``ValueError``.

    Returns
    -------
    pandas.DataFrame
        Copy of ``df`` with the requested columns appended. Flag columns are
        floats (1.0 / 0.0 / NaN).
    """
    from ascicat.prices.composition import (
        composition_critical,
        composition_hhi,
        composition_price,
    )
    from ascicat.prices.hhi import hhi_table

    col = composition_column or element_column
    if col not in df.columns:
        raise KeyError(
            f"element_column/composition_column {col!r} not in dataframe; "
            f"available: {list(df.columns)}"
        )
    if on_missing not in {"nan", "raise"}:
        raise ValueError(f"on_missing must be 'nan' or 'raise', got {on_missing!r}")

    prices = get_price_table()
    critical = get_critical_table()
    us_flags = {el: f["us_critical_2025"] for el, f in critical.items()}
    eu_flags = {el: f["eu_crm_2023"] for el, f in critical.items()}
    element_hhi = hhi_table() if add_hhi else {}

    def _apply(func, value: Any) -> float:
        try:
            out_v = float(func(str(value)))
        except (ValueError, KeyError) as exc:
            if on_missing == "raise":
                raise KeyError(str(exc)) from exc
            return float("nan")
        if on_missing == "raise" and out_v != out_v:  # NaN
            raise KeyError(f"no data for a constituent of {value!r}")
        return out_v

    out = df.copy()
    values = df[col].tolist()
    if add_price:
        out[price_column] = [
            _apply(lambda f: composition_price(
                f, prices, basis=price_basis, zero_cost_elements=zero_cost_elements
            ), v)
            for v in values
        ]
    if add_hhi:
        out[hhi_column] = [
            _apply(lambda f: composition_hhi(
                f, element_hhi, rule=hhi_rule, zero_cost_elements=zero_cost_elements
            ), v)
            for v in values
        ]
    if add_us_critical:
        out[us_critical_column] = [
            _apply(lambda f: composition_critical(
                f, us_flags, zero_cost_elements=zero_cost_elements
            ), v)
            for v in values
        ]
    if add_eu_crm:
        out[eu_crm_column] = [
            _apply(lambda f: composition_critical(
                f, eu_flags, zero_cost_elements=zero_cost_elements
            ), v)
            for v in values
        ]
    return out


def known_elements() -> set[str]:
    """Union of elements covered across all three bundled tables."""
    return (
        set(_load_prices()["prices"].keys())
        | set(_load_critical()["elements"].keys())
    )
