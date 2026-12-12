"""Tests for ``ascicat.prices`` - element price + HHI + criticality."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from ascicat.prices import (
    enrich_dataframe,
    get_critical_table,
    get_price,
    get_price_table,
    get_snapshot_year,
    hhi,
    hhi_from_shares,
    hhi_table,
    is_eu_crm,
    is_us_critical,
    known_elements,
)

# ---------------------------------------------------------------------------
# HHI computation
# ---------------------------------------------------------------------------


class TestHHIFromShares:
    def test_monopoly(self) -> None:
        # one country with 100% → HHI = 100^2 = 10000
        assert hhi_from_shares({"X": 100}) == pytest.approx(10000.0)

    def test_duopoly_50_50(self) -> None:
        # two equal → HHI = 50^2 + 50^2 = 5000
        assert hhi_from_shares({"A": 50, "B": 50}) == pytest.approx(5000.0)

    def test_four_equal_quartiles(self) -> None:
        # HHI = 4 * 25^2 = 2500
        assert hhi_from_shares({"a": 25, "b": 25, "c": 25, "d": 25}) == pytest.approx(
            2500.0
        )

    def test_fractional_input_normalises_to_percent(self) -> None:
        # shares as fractions summing to 1 must give same HHI as percentages
        assert hhi_from_shares({"A": 0.5, "B": 0.5}) == pytest.approx(5000.0)

    def test_unnormalised_input(self) -> None:
        # shares summing to 200 - should still give 5000 after normalisation
        assert hhi_from_shares({"A": 100, "B": 100}) == pytest.approx(5000.0)

    def test_metadata_keys_skipped(self) -> None:
        out = hhi_from_shares({"A": 70, "B": 30, "_estimated": True})
        assert out == pytest.approx(70**2 + 30**2)

    def test_empty_shares_rejected(self) -> None:
        with pytest.raises(ValueError, match="numeric"):
            hhi_from_shares({"_only_metadata": True})

    def test_zero_total_rejected(self) -> None:
        with pytest.raises(ValueError, match="must be > 0"):
            hhi_from_shares({"A": 0, "B": 0})


class TestHHIElementLookup:
    def test_pt_is_highly_concentrated(self) -> None:
        # South Africa-dominated; expect HHI > 5000
        assert hhi("Pt") > 5000.0

    def test_au_is_diffuse(self) -> None:
        # Au is broadly produced; HHI should be well under 1500
        assert hhi("Au") < 1500.0

    def test_ga_is_extreme(self) -> None:
        # China dominates Ga supply (>90%); HHI > 8000
        assert hhi("Ga") > 8000.0

    def test_w_high(self) -> None:
        assert hhi("W") > 6000.0

    def test_unknown_element_raises(self) -> None:
        with pytest.raises(KeyError, match="not in country-shares"):
            hhi("Xx")

    def test_hhi_table_covers_pgms_and_ree(self) -> None:
        table = hhi_table()
        for el in ("Pt", "Pd", "Rh", "Ir", "Ru", "Co", "Ni", "Cu", "Nd"):
            assert el in table
            assert 0.0 <= table[el] <= 10000.0


# ---------------------------------------------------------------------------
# Price lookup
# ---------------------------------------------------------------------------


class TestPriceLookup:
    def test_pt_is_in_pgm_range(self) -> None:
        # 2025-2026 Pt spot ≈ $30k/kg
        p = get_price("Pt")
        assert 10_000.0 < p < 100_000.0

    def test_fe_is_cheap(self) -> None:
        assert get_price("Fe") < 5.0

    def test_unknown_element_raises(self) -> None:
        with pytest.raises(KeyError, match="not in price table"):
            get_price("Xx")

    def test_price_table_dict(self) -> None:
        table = get_price_table()
        assert isinstance(table, dict)
        assert "Pt" in table
        # mutating return value must not affect cache
        table["Pt"] = -1.0
        assert get_price("Pt") > 0.0

    def test_snapshot_year_is_int(self) -> None:
        assert isinstance(get_snapshot_year(), int)
        assert get_snapshot_year() >= 2024  # MCS 2025 reports 2024 estimates


# ---------------------------------------------------------------------------
# Critical-mineral flags
# ---------------------------------------------------------------------------


class TestCriticalFlags:
    def test_iridium_is_us_critical_and_eu_crm(self) -> None:
        assert is_us_critical("Ir")
        assert is_eu_crm("Ir")

    def test_iron_is_neither(self) -> None:
        assert not is_us_critical("Fe")
        assert not is_eu_crm("Fe")

    def test_gold_is_neither(self) -> None:
        assert not is_us_critical("Au")
        assert not is_eu_crm("Au")

    def test_unknown_element_returns_false(self) -> None:
        # innocent until proven critical - no exception for unlisted elements
        assert not is_us_critical("Xx")
        assert not is_eu_crm("Xx")

    def test_critical_table_has_all_pgms(self) -> None:
        table = get_critical_table()
        # The US 2025 list names Ir, Pd, Pt, Rh and Ru; osmium is not on it.
        for pgm in ("Pt", "Pd", "Rh", "Ir", "Ru"):
            assert table[pgm]["us_critical_2025"] is True
        assert table["Os"]["us_critical_2025"] is False
        assert table["Os"]["eu_crm_2023"] is True


# ---------------------------------------------------------------------------
# enrich_dataframe
# ---------------------------------------------------------------------------


class TestEnrichDataframe:
    @pytest.fixture
    def df(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "name": ["pure_Pt", "pure_Cu", "pure_Fe", "fictional"],
                "element": ["Pt", "Cu", "Fe", "Xx"],
            }
        )

    def test_default_enrichment(self, df: pd.DataFrame) -> None:
        out = enrich_dataframe(df)
        assert "cost_USD_per_kg" in out.columns
        assert "HHI" in out.columns
        assert "is_us_critical_2025" in out.columns
        # known elements get real values
        assert out.loc[0, "cost_USD_per_kg"] > 1000.0  # Pt expensive
        assert out.loc[1, "cost_USD_per_kg"] < 50.0  # Cu cheap
        # unknown element gets NaN by default
        assert math.isnan(out.loc[3, "cost_USD_per_kg"])
        # an unknown element is never silently "not critical"
        assert math.isnan(out.loc[3, "is_us_critical_2025"])

    def test_on_missing_raise(self, df: pd.DataFrame) -> None:
        with pytest.raises(KeyError):
            enrich_dataframe(df, on_missing="raise")

    def test_invalid_on_missing(self, df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="on_missing"):
            enrich_dataframe(df, on_missing="ignore")

    def test_missing_element_column(self) -> None:
        df = pd.DataFrame({"x": [1, 2, 3]})
        with pytest.raises(KeyError, match="element_column"):
            enrich_dataframe(df)

    def test_eu_crm_opt_in(self, df: pd.DataFrame) -> None:
        out = enrich_dataframe(df, add_eu_crm=True)
        assert "is_eu_crm_2023" in out.columns

    def test_disable_individual_columns(self, df: pd.DataFrame) -> None:
        out = enrich_dataframe(df, add_hhi=False, add_us_critical=False)
        assert "HHI" not in out.columns
        assert "is_us_critical_2025" not in out.columns
        assert "cost_USD_per_kg" in out.columns

    def test_custom_column_names(self, df: pd.DataFrame) -> None:
        out = enrich_dataframe(
            df,
            price_column="USD_per_kg",
            hhi_column="hhi_2026",
            us_critical_column="critical_us",
        )
        assert "USD_per_kg" in out.columns
        assert "hhi_2026" in out.columns
        assert "critical_us" in out.columns

    def test_input_df_not_mutated(self, df: pd.DataFrame) -> None:
        snapshot = df.copy()
        _ = enrich_dataframe(df)
        pd.testing.assert_frame_equal(df, snapshot)


def test_known_elements_returns_set() -> None:
    elements = known_elements()
    assert isinstance(elements, set)
    assert "Pt" in elements
    assert "Fe" in elements
    assert "Cu" in elements
