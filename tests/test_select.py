"""Tests for ``ascicat.select.select_batch``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ascicat.calculator import ASCICalculator
from ascicat.reactions import get_default_config
from ascicat.select import select_batch

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ranked() -> pd.DataFrame:
    # Three near-duplicate high scorers clustered at the origin in pillar space,
    # plus one distinct, lower-scoring candidate far away.
    return pd.DataFrame(
        {
            "name": ["A1", "A2", "A3", "B"],
            "ASCI_score": [0.90, 0.89, 0.88, 0.70],
            "S_activity": [0.00, 0.01, 0.02, 1.0],
            "S_stability": [0.00, 0.01, 0.00, 1.0],
            "S_cost": [0.00, 0.00, 0.01, 1.0],
        }
    )


# ---------------------------------------------------------------------------
# Output shape and ordering
# ---------------------------------------------------------------------------


def test_returns_n_with_batch_order(ranked: pd.DataFrame) -> None:
    out = select_batch(ranked, 2)
    assert len(out) == 2
    assert list(out["batch_order"]) == [1, 2]


def test_caps_at_pool(ranked: pd.DataFrame) -> None:
    out = select_batch(ranked, 10)
    assert len(out) == 4  # only four eligible candidates exist


def test_first_pick_is_top_scorer(ranked: pd.DataFrame) -> None:
    out = select_batch(ranked, 3, diversity_weight=0.5)
    assert out.iloc[0]["name"] == "A1"


# ---------------------------------------------------------------------------
# Diversity behaviour
# ---------------------------------------------------------------------------


def test_diversity_zero_is_top_n_by_score(ranked: pd.DataFrame) -> None:
    out = select_batch(ranked, 2, diversity_weight=0.0)
    assert list(out["name"]) == ["A1", "A2"]


def test_diversity_one_picks_the_distinct_candidate(ranked: pd.DataFrame) -> None:
    out = select_batch(ranked, 2, diversity_weight=1.0)
    assert set(out["name"]) == {"A1", "B"}


def test_deterministic(ranked: pd.DataFrame) -> None:
    a = select_batch(ranked, 3, diversity_weight=0.5)
    b = select_batch(ranked, 3, diversity_weight=0.5)
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------------------
# Feature-column resolution
# ---------------------------------------------------------------------------


def test_custom_feature_cols() -> None:
    df = pd.DataFrame(
        {
            "name": ["a", "b", "c"],
            "ASCI_score": [0.9, 0.8, 0.7],
            "x": [0.0, 0.1, 5.0],
            "y": [0.0, 0.1, 5.0],
        }
    )
    out = select_batch(df, 2, feature_cols=("x", "y"), diversity_weight=1.0)
    assert set(out["name"]) == {"a", "c"}


def test_missing_pillars_without_feature_cols_raises() -> None:
    df = pd.DataFrame({"name": ["a", "b"], "ASCI_score": [0.9, 0.8]})
    with pytest.raises(ValueError, match="feature_cols"):
        select_batch(df, 1)


def test_unknown_feature_col_raises(ranked: pd.DataFrame) -> None:
    with pytest.raises(KeyError):
        select_batch(ranked, 2, feature_cols=("nope",))


# ---------------------------------------------------------------------------
# Validation and NaN handling
# ---------------------------------------------------------------------------


def test_invalid_n_select(ranked: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="n_select"):
        select_batch(ranked, 0)


def test_invalid_diversity_weight(ranked: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="diversity_weight"):
        select_batch(ranked, 2, diversity_weight=1.5)


def test_missing_score_col_raises(ranked: pd.DataFrame) -> None:
    with pytest.raises(KeyError):
        select_batch(ranked.drop(columns=["ASCI_score"]), 2)


def test_nan_score_excluded(ranked: pd.DataFrame) -> None:
    df = ranked.copy()
    df.loc[df["name"] == "A1", "ASCI_score"] = np.nan
    out = select_batch(df, 3)
    assert "A1" not in set(out["name"])


# ---------------------------------------------------------------------------
# Integration with the ranking pipeline
# ---------------------------------------------------------------------------


def test_integration_with_rank() -> None:
    df = pd.DataFrame(
        {
            "name": ["Pt", "Pd", "Ni", "MoS2_edge", "Au", "Cu"],
            "dG_H": [-0.09, -0.18, -0.28, 0.06, 0.30, 0.10],
            "surface_energy": [2.49, 2.00, 2.45, 0.50, 1.51, 1.79],
            "cost_USD_per_kg": [32_000.0, 50_000.0, 18.0, 200.0, 75_000.0, 9.0],
            "HHI": [6800, 6800, 1500, 4500, 1200, 1500],
        }
    )
    ranked = ASCICalculator(get_default_config("HER")).rank(df)
    out = select_batch(ranked, 3)
    assert len(out) == 3
    assert list(out["batch_order"]) == [1, 2, 3]
    assert "ASCI_score" in out.columns
