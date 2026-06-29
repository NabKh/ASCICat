"""Tests for hypervolume, crowding, and data-driven weighting in ``analyze``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ascicat.analyze import (
    ResultsAnalyzer,
    critic_weights,
    crowding_distance,
    entropy_weights,
    hypervolume,
)
from ascicat.calculator import ASCICalculator
from ascicat.reactions import get_default_config

# ---------------------------------------------------------------------------
# Hypervolume
# ---------------------------------------------------------------------------


class TestHypervolume:
    def test_2d_single_point(self) -> None:
        assert hypervolume(np.array([[2.0, 3.0]])) == pytest.approx(6.0)

    def test_2d_staircase(self) -> None:
        # union of [0,3]x[0,1] and [0,1]x[0,3] minus the [0,1]^2 overlap = 5
        hv = hypervolume(np.array([[3.0, 1.0], [1.0, 3.0]]))
        assert hv == pytest.approx(5.0)

    def test_3d_box(self) -> None:
        assert hypervolume(np.array([[2.0, 2.0, 2.0]])) == pytest.approx(8.0)

    def test_dominated_points_ignored(self) -> None:
        hv = hypervolume(np.array([[3.0, 3.0], [1.0, 1.0]]))
        assert hv == pytest.approx(9.0)

    def test_nothing_above_reference_is_zero(self) -> None:
        assert hypervolume(np.array([[0.0, 0.0]])) == 0.0

    def test_more_than_three_objectives_raises(self) -> None:
        with pytest.raises(NotImplementedError):
            hypervolume(np.zeros((2, 4)) + 0.5)


# ---------------------------------------------------------------------------
# Crowding distance
# ---------------------------------------------------------------------------


class TestCrowdingDistance:
    def test_small_set_all_infinite(self) -> None:
        d = crowding_distance(np.array([[0.0, 1.0], [1.0, 0.0]]))
        assert np.isinf(d).all()

    def test_endpoints_infinite_middle_finite(self) -> None:
        d = crowding_distance(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]))
        assert np.isinf(d[0]) and np.isinf(d[2])
        assert np.isfinite(d[1]) and d[1] == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Objective weighting
# ---------------------------------------------------------------------------


class TestObjectiveWeights:
    def test_entropy_favours_the_varying_column(self) -> None:
        mat = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
        w = entropy_weights(mat)
        assert w[0] == pytest.approx(0.0, abs=1e-9)
        assert w[1] == pytest.approx(1.0, abs=1e-9)
        assert w.sum() == pytest.approx(1.0)

    def test_critic_zeroes_constant_column(self) -> None:
        mat = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
        w = critic_weights(mat)
        assert w[0] == pytest.approx(0.0, abs=1e-9)
        assert w.sum() == pytest.approx(1.0)

    def test_entropy_requires_nonnegative(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            entropy_weights(np.array([[-1.0, 1.0], [1.0, 2.0]]))

    def test_too_few_rows(self) -> None:
        with pytest.raises(ValueError):
            entropy_weights(np.array([[1.0, 2.0]]))


# ---------------------------------------------------------------------------
# Integration through ResultsAnalyzer
# ---------------------------------------------------------------------------


@pytest.fixture
def ranked() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "name": ["Pt", "Pd", "Ni", "MoS2_edge", "Au", "Cu"],
            "dG_H": [-0.09, -0.18, -0.28, 0.06, 0.30, 0.10],
            "surface_energy": [2.49, 2.00, 2.45, 0.50, 1.51, 1.79],
            "cost_USD_per_kg": [32_000.0, 50_000.0, 18.0, 200.0, 75_000.0, 9.0],
            "HHI": [6800, 6800, 1500, 4500, 1200, 1500],
        }
    )
    return ASCICalculator(get_default_config("HER")).rank(df)


def test_pareto_hypervolume_in_unit_cube(ranked: pd.DataFrame) -> None:
    cfg = get_default_config("HER")
    hv = ResultsAnalyzer(ranked, cfg).pareto_hypervolume()
    assert 0.0 < hv <= 1.0  # pillar scores live in the unit cube

def test_data_driven_weights_sum_to_one(ranked: pd.DataFrame) -> None:
    cfg = get_default_config("HER")
    ana = ResultsAnalyzer(ranked, cfg)
    for method in ("entropy", "critic"):
        w = ana.data_driven_weights(method=method)
        assert len(w) == 3
        assert sum(w) == pytest.approx(1.0)
        assert all(x >= 0 for x in w)


def test_summary_reports_hypervolume(ranked: pd.DataFrame) -> None:
    cfg = get_default_config("HER")
    summary = ResultsAnalyzer(ranked, cfg).summary()
    assert summary["pareto_hypervolume"] is not None
    assert summary["pareto_hypervolume"] >= 0.0
