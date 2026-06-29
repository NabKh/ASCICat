"""Element prices, criticality, and convenience lookups.

Three functions read the bundled YAML files:

- :func:`get_price` - element price in USD/kg (snapshot 2026).
- :func:`is_us_critical` - US 2025 Final List of Critical Minerals.
- :func:`is_eu_crm` - EU CRM 2023 list.

Plus a vectorised :func:`enrich_dataframe` helper that adds a standard
set of price / HHI / criticality columns to a candidate dataframe so the
built-in reaction defaults run without extra setup.

Refresh policy
--------------
The bundled YAML files are *snapshots*. To refresh:

1. Run ``python -m ascicat.prices.fetch_usgs`` to pull new USGS data
   (requires the maintainer's USGS API workflow - see ``fetch_usgs.py``).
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

from ascicat.prices.hhi import hhi as compute_hhi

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

    Returns ``False`` for elements not present in the table (instead of
    raising) - this matches the "innocent until proven critical" intent.
    Use :func:`get_critical_table` to introspect coverage.
    """
    data = _load_critical()["elements"]
    if element not in data:
        return False
    return bool(data[element].get("us_critical_2025", False))


def is_eu_crm(element: str) -> bool:
    """Whether ``element`` is on the EU CRM 2023 list."""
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
    add_price: bool = True,
    add_hhi: bool = True,
    add_us_critical: bool = True,
    add_eu_crm: bool = False,
    price_column: str = "cost_USD_per_kg",
    hhi_column: str = "HHI",
    us_critical_column: str = "is_us_critical_2025",
    eu_crm_column: str = "is_eu_crm_2023",
    on_missing: str = "nan",
) -> pd.DataFrame:
    """Add price / HHI / criticality columns to a candidate dataframe.

    Parameters
    ----------
    df : pandas.DataFrame
        Candidate dataframe with one row per catalyst.
    element_column : str, optional
        Name of the column holding the (case-sensitive) element symbol.
        For alloys, supply the dominant or most-expensive element here;
        for genuine alloy cost the user is expected to compute a
        composition-weighted price externally.
    add_price, add_hhi, add_us_critical, add_eu_crm : bool, optional
        Toggle individual enrichments.
    price_column, hhi_column, us_critical_column, eu_crm_column : str, optional
        Output column names.
    on_missing : {'nan', 'raise'}, optional
        Behaviour when an element is not in the bundled tables.
        ``'nan'`` (default) leaves the cell as NaN (False for binary cols);
        ``'raise'`` raises ``KeyError``.

    Returns
    -------
    pandas.DataFrame
        Copy of ``df`` with the requested columns appended.
    """
    if element_column not in df.columns:
        raise KeyError(
            f"element_column {element_column!r} not in dataframe; "
            f"available: {list(df.columns)}"
        )
    if on_missing not in {"nan", "raise"}:
        raise ValueError(f"on_missing must be 'nan' or 'raise', got {on_missing!r}")

    out = df.copy()

    def _safe(call, element: str, *, default: Any) -> Any:
        try:
            return call(element)
        except KeyError:
            if on_missing == "raise":
                raise
            return default

    if add_price:
        out[price_column] = [
            _safe(get_price, el, default=float("nan")) for el in df[element_column]
        ]
    if add_hhi:
        out[hhi_column] = [
            _safe(compute_hhi, el, default=float("nan"))
            for el in df[element_column]
        ]
    if add_us_critical:
        out[us_critical_column] = [
            int(_safe(is_us_critical, el, default=False))
            for el in df[element_column]
        ]
    if add_eu_crm:
        out[eu_crm_column] = [
            int(_safe(is_eu_crm, el, default=False)) for el in df[element_column]
        ]
    return out


def known_elements() -> set[str]:
    """Union of elements covered across all three bundled tables."""
    return (
        set(_load_prices()["prices"].keys())
        | set(_load_critical()["elements"].keys())
    )
