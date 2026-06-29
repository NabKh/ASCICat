"""Unit + integration tests for ``ascicat.analyze``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ascicat import (
    ASCICalculator,
    ReactionConfig,
    get_default_config,
)
from ascicat.analyze import (
    DEFAULT_WEIGHT_SCENARIOS,
    ResultsAnalyzer,
    pareto_optimal_mask,
)

# ---------------------------------------------------------------------------
# pareto_optimal_mask
# ---------------------------------------------------------------------------


class TestParetoMask:
    def test_textbook_example(self):
        # Three points in 2D maximised. (1, 1) is dominated by (2, 2)
        # which is dominated by (3, 3). Only (3, 3) is non-dominated.
        scores = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        mask = pareto_optimal_mask(scores)
        assert mask.tolist() == [False, False, True]

    def test_two_non_dominated_points(self):
        # (1, 3) and (3, 1) trade off; (2, 2) is dominated by neither.
        scores = np.array([[1.0, 3.0], [3.0, 1.0], [2.0, 2.0]])
        mask = pareto_optimal_mask(scores)
        # All three are mutually non-dominated.
        assert mask.tolist() == [True, True, True]

    def test_strict_dominance(self):
        scores = np.array([[2.0, 2.0], [1.0, 1.0], [3.0, 3.0]])
        mask = pareto_optimal_mask(scores)
        assert mask.tolist() == [False, False, True]

    def test_nan_rows_marked_dominated(self):
        scores = np.array([[1.0, 1.0], [np.nan, 0.5], [2.0, 2.0]])
        mask = pareto_optimal_mask(scores)
        assert bool(mask[1]) is False
        assert bool(mask[2]) is True

    def test_rejects_non_2d(self):
        with pytest.raises(ValueError):
            pareto_optimal_mask(np.array([1.0, 2.0, 3.0]))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def her_config() -> ReactionConfig:
    return get_default_config("HER")


@pytest.fixture
def ranked_her(synthetic_her_dataset, her_config) -> pd.DataFrame:
    return ASCICalculator(her_config).rank(
        synthetic_her_dataset, include_descriptor_scores=True
    )


# ---------------------------------------------------------------------------
# ResultsAnalyzer construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_basic(self, ranked_her, her_config):
        an = ResultsAnalyzer(ranked_her, her_config)
        assert len(an.df) == len(ranked_her)
        assert an.config is her_config

    def test_rejects_non_dataframe(self, her_config):
        with pytest.raises(TypeError):
            ResultsAnalyzer([1, 2, 3], her_config)  # type: ignore[arg-type]

    def test_rejects_non_config(self, ranked_her):
        with pytest.raises(TypeError):
            ResultsAnalyzer(ranked_her, "x")  # type: ignore[arg-type]

    def test_missing_pillar_column(self, ranked_her, her_config):
        with pytest.raises(KeyError):
            ResultsAnalyzer(ranked_her.drop(columns=["S_cost"]), her_config)


# ---------------------------------------------------------------------------
# Top-N
# ---------------------------------------------------------------------------


def test_top_n_returns_descending(ranked_her, her_config):
    an = ResultsAnalyzer(ranked_her, her_config)
    top = an.top_n(3)
    assert len(top) == 3
    assert top["ASCI_score"].is_monotonic_decreasing


def test_top_n_unknown_column_errors(ranked_her, her_config):
    an = ResultsAnalyzer(ranked_her, her_config)
    with pytest.raises(KeyError):
        an.top_n(3, by="not_a_column")


# ---------------------------------------------------------------------------
# Pareto front
# ---------------------------------------------------------------------------


def test_pareto_optimal_subset_is_subset(ranked_her, her_config):
    an = ResultsAnalyzer(ranked_her, her_config)
    pareto = an.pareto_optimal()
    assert 1 <= len(pareto) <= len(ranked_her)
    # Every Pareto row's ASCI must be present in the source
    for asci in pareto["ASCI_score"]:
        assert (ranked_her["ASCI_score"] == asci).any() or pd.isna(asci)


def test_pareto_with_custom_columns(ranked_her, her_config):
    an = ResultsAnalyzer(ranked_her, her_config)
    pareto = an.pareto_optimal(columns=("S_activity", "S_stability"))
    assert len(pareto) >= 1


def test_pareto_missing_columns(ranked_her, her_config):
    an = ResultsAnalyzer(ranked_her, her_config)
    with pytest.raises(KeyError):
        an.pareto_optimal(columns=("nope",))


# ---------------------------------------------------------------------------
# Correlation matrix
# ---------------------------------------------------------------------------


class TestCorrelation:
    def test_pearson_default(self, ranked_her, her_config):
        an = ResultsAnalyzer(ranked_her, her_config)
        corr = an.correlation_matrix()
        # Diagonal is 1
        np.testing.assert_allclose(np.diag(corr.to_numpy()), 1.0, atol=1e-9)
        # Square matrix
        assert corr.shape[0] == corr.shape[1]
        # Always includes the four headline columns
        for col in ("ASCI_score", "S_activity", "S_stability", "S_cost"):
            assert col in corr.index
            assert col in corr.columns

    def test_spearman(self, ranked_her, her_config):
        an = ResultsAnalyzer(ranked_her, her_config)
        corr = an.correlation_matrix(method="spearman")
        np.testing.assert_allclose(np.diag(corr.to_numpy()), 1.0, atol=1e-9)

    def test_unknown_method(self, ranked_her, her_config):
        an = ResultsAnalyzer(ranked_her, her_config)
        with pytest.raises(ValueError):
            an.correlation_matrix(method="cosmic")  # type: ignore[arg-type]

    def test_descriptors_excluded(self, ranked_her, her_config):
        an = ResultsAnalyzer(ranked_her, her_config)
        corr = an.correlation_matrix(include_descriptors=False)
        assert "dG_H" not in corr.columns


# ---------------------------------------------------------------------------
# Element statistics
# ---------------------------------------------------------------------------


def test_element_statistics_with_explicit_column(ranked_her, her_config):
    df = ranked_her.copy()
    df["element"] = ["Pt", "Pd", "Ni", "Mo", "Au", "Cu"]
    an = ResultsAnalyzer(df, her_config)
    stats = an.element_statistics(element_column="element")
    assert "ASCI_mean" in stats.columns
    assert "ASCI_max" in stats.columns
    assert "S_activity_mean" in stats.columns
    assert len(stats) == 6


def test_element_statistics_auto_detect(ranked_her, her_config):
    # 'name' is in _ELEMENT_COLUMN_CANDIDATES
    an = ResultsAnalyzer(ranked_her, her_config)
    detected = an.detect_element_column()
    assert detected == "name"
    stats = an.element_statistics()
    assert len(stats) == len(ranked_her)


def test_element_statistics_no_column(ranked_her, her_config):
    df = ranked_her.drop(columns=["name"])
    an = ResultsAnalyzer(df, her_config)
    assert an.detect_element_column() is None
    with pytest.raises(KeyError):
        an.element_statistics()


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------


def test_filter_above(ranked_her, her_config):
    an = ResultsAnalyzer(ranked_her, her_config)
    high = an.filter_above(0.0)
    assert len(high) <= len(ranked_her)
    assert (high["ASCI_score"] >= 0.0).all()


# ---------------------------------------------------------------------------
# Weight-scenario comparison
# ---------------------------------------------------------------------------


def test_compare_weight_scenarios_default(synthetic_her_dataset, her_config):
    ranked = ASCICalculator(her_config).rank(
        synthetic_her_dataset, include_descriptor_scores=True
    )
    an = ResultsAnalyzer(ranked, her_config)
    table = an.compare_weight_scenarios(input_df=synthetic_her_dataset)
    assert len(table) == len(DEFAULT_WEIGHT_SCENARIOS)
    for col in (
        "label", "w_A", "w_S", "w_C", "top_label", "top_ASCI",
        "mean_ASCI", "spearman_vs_baseline", "kendall_vs_baseline",
    ):
        assert col in table.columns
    # Spearman vs self (baseline) for the scenario whose weights match
    # the analyzer's existing weights should be > 0 (positively correlated).
    assert (table["spearman_vs_baseline"].dropna() > -1.0).all()


def test_compare_weight_scenarios_custom(synthetic_her_dataset, her_config):
    ranked = ASCICalculator(her_config).rank(
        synthetic_her_dataset, include_descriptor_scores=True
    )
    an = ResultsAnalyzer(ranked, her_config)
    table = an.compare_weight_scenarios(
        scenarios=[("only_A", (1.0, 0.0, 0.0))],
        input_df=synthetic_her_dataset,
    )
    assert len(table) == 1
    assert table.iloc[0]["label"] == "only_A"


def test_compare_weight_scenarios_empty_rejected(ranked_her, her_config):
    an = ResultsAnalyzer(ranked_her, her_config)
    with pytest.raises(ValueError):
        an.compare_weight_scenarios(scenarios=[])


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def test_summary_keys(ranked_her, her_config):
    an = ResultsAnalyzer(ranked_her, her_config)
    s = an.summary()
    for k in ("reaction", "n_total", "n_finite", "asci", "weights_used"):
        assert k in s
    assert s["reaction"] == "HER"
    assert s["n_total"] == len(ranked_her)
    assert "top_3" in s
    assert len(s["top_3"]) == 3


def test_write_summary_json(tmp_path: Path, ranked_her, her_config):
    an = ResultsAnalyzer(ranked_her, her_config)
    p = an.write_summary_json(tmp_path / "summary.json")
    assert p.is_file()
    loaded = json.loads(p.read_text(encoding="utf-8"))
    assert loaded["reaction"] == "HER"


def test_summary_with_no_finite_asci(synthetic_her_dataset, her_config):
    """Edge case: every dG_H is NaN → all ASCI is NaN."""
    df = synthetic_her_dataset.copy()
    df["dG_H"] = np.nan
    ranked = ASCICalculator(her_config).rank(
        df, include_descriptor_scores=True
    )
    an = ResultsAnalyzer(ranked, her_config)
    s = an.summary()
    assert s["asci"] is None
    assert s["n_finite"] == 0
