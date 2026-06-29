"""Prices, supply concentration (HHI), and critical-minerals data.

Public API::

    from ascicat.prices import (
        get_price, get_snapshot_year, get_price_table,
        is_us_critical, is_eu_crm, get_critical_table,
        hhi, hhi_from_shares, hhi_table,
        enrich_dataframe, known_elements,
    )

The bundled YAML files are snapshots that ship with the package so users
don't depend on network access at runtime. Refresh annually via
``python -m ascicat.prices.fetch_usgs``.
"""

from __future__ import annotations

from ascicat.prices.hhi import hhi, hhi_from_shares, hhi_table
from ascicat.prices.prices import (
    enrich_dataframe,
    get_critical_table,
    get_price,
    get_price_table,
    get_snapshot_year,
    is_eu_crm,
    is_us_critical,
    known_elements,
)

__all__ = [
    "get_price",
    "get_snapshot_year",
    "get_price_table",
    "is_us_critical",
    "is_eu_crm",
    "get_critical_table",
    "hhi",
    "hhi_from_shares",
    "hhi_table",
    "enrich_dataframe",
    "known_elements",
]
