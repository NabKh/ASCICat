"""Tests for ``ascicat.descriptors`` (public descriptor builders)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ascicat.descriptors import (
    faradaic_efficiency_descriptor,
    selectivity_descriptor,
    selectivity_margin,
    synthesizability_descriptor,
)
from ascicat.reactions._common import cost_descriptor
from ascicat.scoring_registry import ScoringRegistry
from ascicat.spec import DescriptorSpec


class TestSelectivityMargin:
    def test_margin_is_competitor_minus_target(self) -> None:
        df = pd.DataFrame({"dG_target": [0.1, 0.5], "dG_comp": [0.4, 0.2]})
        out = selectivity_margin(df, "dG_target", "dG_comp")
        np.testing.assert_allclose(out["selectivity_margin"], [0.3, -0.3])

    def test_does_not_mutate_input(self) -> None:
        df = pd.DataFrame({"a": [1.0], "b": [2.0]})
        selectivity_margin(df, "a", "b")
        assert "selectivity_margin" not in df.columns

    def test_missing_column_raises(self) -> None:
        df = pd.DataFrame({"a": [1.0]})
        with pytest.raises(KeyError):
            selectivity_margin(df, "a", "b")


class TestSelectivityDescriptor:
    def test_returns_valid_spec(self) -> None:
        d = selectivity_descriptor()
        assert isinstance(d, DescriptorSpec)
        assert d.scoring == "sigmoid"
        assert d.references  # carries a citation

    def test_more_positive_margin_scores_higher(self) -> None:
        d = selectivity_descriptor(midpoint=0.0, width=0.2)
        fn = ScoringRegistry.get(d.scoring)
        scores = fn(np.array([-0.5, 0.0, 0.5]), dict(d.params))
        assert scores[0] < scores[1] < scores[2]
        assert scores[1] == pytest.approx(0.5)


class TestFaradaicEfficiencyDescriptor:
    def test_returns_valid_spec(self) -> None:
        d = faradaic_efficiency_descriptor()
        assert isinstance(d, DescriptorSpec)
        assert d.scoring == "higher_is_better_linear"

    def test_linear_in_unit_interval(self) -> None:
        d = faradaic_efficiency_descriptor()
        fn = ScoringRegistry.get(d.scoring)
        scores = fn(np.array([0.0, 0.5, 1.0]), dict(d.params))
        np.testing.assert_allclose(scores, [0.0, 0.5, 1.0])


class TestSynthesizabilityDescriptor:
    def test_score_kind_higher_is_better(self) -> None:
        d = synthesizability_descriptor("synth", kind="score")
        assert d.scoring == "higher_is_better_linear"
        fn = ScoringRegistry.get(d.scoring)
        scores = fn(np.array([0.0, 0.5, 1.0]), dict(d.params))
        np.testing.assert_allclose(scores, [0.0, 0.5, 1.0])

    def test_e_hull_kind_lower_is_better(self) -> None:
        d = synthesizability_descriptor("E_hull", kind="e_hull")
        assert d.scoring == "lower_is_better_linear"
        assert d.references  # carries the Sun 2016 citation
        fn = ScoringRegistry.get(d.scoring)
        scores = fn(np.array([0.0, 0.05, 0.1]), dict(d.params))
        np.testing.assert_allclose(scores, [1.0, 0.5, 0.0])

    def test_invalid_kind_raises(self) -> None:
        with pytest.raises(ValueError, match="kind"):
            synthesizability_descriptor("x", kind="nope")


class TestCostUncertaintyHook:
    def test_uncertainty_column_is_set(self) -> None:
        d = cost_descriptor(uncertainty_column="cost_sigma")
        assert d.uncertainty_column == "cost_sigma"

    def test_default_has_no_uncertainty_column(self) -> None:
        assert cost_descriptor().uncertainty_column is None
