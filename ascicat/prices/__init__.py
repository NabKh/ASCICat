"""Prices, supply concentration (HHI), and critical-minerals data.

Public API::

    from ascicat.prices import (
        get_price, get_snapshot_year, get_price_table,
        is_us_critical, is_eu_crm, get_critical_table,
        hhi, hhi_from_shares, hhi_table,
        enrich_dataframe, known_elements,
        parse_composition, composition_price, composition_hhi,
        composition_critical,
    )

The bundled YAML files are snapshots that ship with the package so users
don't depend on network access at runtime. Prices follow USGS Mineral
Commodity Summaries 2025 (2024 estimates); see the header of each file for
sources, and :mod:`ascicat.prices.composition` for how element data are
aggregated to a material.
"""

from __future__ import annotations

from ascicat.prices.composition import (
    composition_critical,
    composition_hhi,
    composition_price,
    parse_composition,
)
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
    "parse_composition",
    "composition_price",
    "composition_hhi",
    "composition_critical",
]
