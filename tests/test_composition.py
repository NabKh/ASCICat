"""Composition parsing and composition-level price, HHI and criticality."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from ascicat.prices import enrich_dataframe, get_price_table, hhi_table
from ascicat.prices.composition import (
    ATOMIC_WEIGHTS,
    composition_critical,
    composition_hhi,
    composition_price,
    mass_fractions,
    parse_composition,
)


class TestParse:
    @pytest.mark.parametrize(
        ("formula", "expected"),
        [
            ("Pt", {"Pt": 1.0}),
            ("Cu3Pt", {"Cu": 3.0, "Pt": 1.0}),
            ("Fe2Sb4", {"Fe": 2.0, "Sb": 4.0}),
            ("Co(BiO3)2", {"Co": 1.0, "Bi": 2.0, "O": 6.0}),
            ("Na2Se2O7", {"Na": 2.0, "Se": 2.0, "O": 7.0}),
            ("Pt0.5Au0.5", {"Pt": 0.5, "Au": 0.5}),
            ("Pt-0.5-Au-0.5", {"Pt": 0.5, "Au": 0.5}),
            ("Cu-0.75-Sn-0.25", {"Cu": 0.75, "Sn": 0.25}),
        ],
    )
    def test_formulas(self, formula: str, expected: dict[str, float]) -> None:
        assert parse_composition(formula) == pytest.approx(expected)

    @pytest.mark.parametrize("bad", ["", "Xx2", "Cu(Pt", "3Cu", "Cu)"])
    def test_rejects(self, bad: str) -> None:
        with pytest.raises(ValueError):
            parse_composition(bad)


class TestPrice:
    def test_single_element_equals_table(self) -> None:
        prices = get_price_table()
        assert composition_price("Pt", prices) == pytest.approx(prices["Pt"])

    def test_mass_weighting_by_hand(self) -> None:
        prices = {"Cu": 10.0, "Pt": 1000.0}
        m_cu, m_pt = 3 * ATOMIC_WEIGHTS["Cu"], ATOMIC_WEIGHTS["Pt"]
        expected = (m_cu * 10.0 + m_pt * 1000.0) / (m_cu + m_pt)
        assert composition_price("Cu3Pt", prices) == pytest.approx(expected)
        # atomic weighting differs and is available only on request
        assert composition_price("Cu3Pt", prices, basis="atomic") == pytest.approx(
            0.75 * 10.0 + 0.25 * 1000.0
        )

    def test_heavy_element_weighs_more_by_mass(self) -> None:
        prices = {"Cu": 10.0, "Ir": 100000.0}
        assert composition_price("Cu3Ir", prices) > composition_price(
            "Cu3Ir", prices, basis="atomic"
        )

    def test_oxygen_carries_mass_but_no_price(self) -> None:
        prices = {"Pb": 2.0}
        w_pb = mass_fractions(parse_composition("PbO2"))["Pb"]
        assert composition_price("PbO2", prices) == pytest.approx(2.0 * w_pb)

    def test_missing_price_is_nan(self) -> None:
        assert math.isnan(composition_price("CuHg", {"Cu": 9.0}))


class TestHHIAndCritical:
    def test_max_rule(self) -> None:
        h = {"Cu": 1000.0, "Pt": 5000.0}
        assert composition_hhi("Cu3Pt", h) == 5000.0
        mw = composition_hhi("Cu3Pt", h, rule="mass_weighted")
        assert 1000.0 < mw < 5000.0

    def test_missing_hhi_is_nan(self) -> None:
        assert math.isnan(composition_hhi("CuSb", {"Cu": 1000.0}))

    def test_any_critical_constituent_flags(self) -> None:
        flags = {"Cu": False, "Pt": True}
        assert composition_critical("Cu3Pt", flags) == 1.0
        assert composition_critical("Cu", flags) == 0.0
        assert math.isnan(composition_critical("CuHg", flags))
        # a known critical constituent is enough even if another is unknown
        assert composition_critical("PtHg", flags) == 1.0


class TestEnrichAlloys:
    def test_alloy_gets_price_hhi_and_flag(self) -> None:
        df = pd.DataFrame({"formula": ["Cu3Pt", "Pt", "Fe2Sb4"]})
        out = enrich_dataframe(df, composition_column="formula", add_eu_crm=True)
        assert not out["cost_USD_per_kg"].isna().any()
        assert out.loc[0, "is_us_critical_2025"] == 1.0  # Pt is critical
        assert out.loc[0, "HHI"] == pytest.approx(hhi_table()["Pt"])

    def test_element_column_accepts_formulas(self) -> None:
        df = pd.DataFrame({"element": ["Cu3Pt"]})
        out = enrich_dataframe(df)
        assert out.loc[0, "cost_USD_per_kg"] > get_price_table()["Cu"]
