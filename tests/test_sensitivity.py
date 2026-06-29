"""Tests for ``ascicat.sensitivity.SensitivityAnalyzer``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ascicat.calculator import ASCICalculator
from ascicat.reactions import get_default_config
from ascicat.sensitivity import SensitivityAnalyzer
from ascicat.spec import DescriptorSpec, PillarSpec, ReactionConfig

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def her_config() -> ReactionConfig:
    return get_default_config("HER")


@pytest.fixture
def her_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": ["Pt", "Pd", "Ni", "MoS2_edge", "Au", "Cu"],
            "dG_H": [-0.09, -0.18, -0.28, 0.06, 0.30, 0.10],
            "dG_H_sigma": [0.05, 0.06, 0.07, 0.10, 0.08, 0.06],
            "surface_energy": [2.49, 2.00, 2.45, 0.50, 1.51, 1.79],
            "cost_USD_per_kg": [32_000.0, 50_000.0, 18.0, 200.0, 75_000.0, 9.0],
            "HHI": [6800, 6800, 1500, 4500, 1200, 1500],
        }
    )


@pytest.fixture
def analyzer(her_config: ReactionConfig, her_df: pd.DataFrame) -> SensitivityAnalyzer:
    calc = ASCICalculator(her_config)
    return SensitivityAnalyzer(calc, her_df)


# ---------------------------------------------------------------------------
# Weight bootstrap
# ---------------------------------------------------------------------------


class TestWeightBootstrap:
    def test_output_shape(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.weight_bootstrap(n_samples=50, seed=42)
        assert len(result) == 6
        for col in ("rank_median", "rank_p5", "rank_p95", "rank_mean", "rank_std",
                     "ASCI_median", "ASCI_p5", "ASCI_p95"):
            assert col in result.columns

    def test_reproducible_with_seed(self, analyzer: SensitivityAnalyzer) -> None:
        r1 = analyzer.weight_bootstrap(n_samples=100, seed=123)
        r2 = analyzer.weight_bootstrap(n_samples=100, seed=123)
        pd.testing.assert_frame_equal(r1, r2)

    def test_different_seeds_differ(self, analyzer: SensitivityAnalyzer) -> None:
        r1 = analyzer.weight_bootstrap(n_samples=200, seed=1)
        r2 = analyzer.weight_bootstrap(n_samples=200, seed=2)
        assert not np.allclose(r1["rank_mean"].to_numpy(), r2["rank_mean"].to_numpy())

    def test_zero_sigma_returns_deterministic(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.weight_bootstrap(n_samples=30, sigma=0.0, seed=42)
        assert result["rank_std"].max() == 0.0

    def test_rank_bounds(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.weight_bootstrap(n_samples=100, seed=42)
        assert result["rank_p5"].min() >= 1.0
        assert result["rank_p95"].max() <= 6.0

    def test_asci_in_unit_interval(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.weight_bootstrap(n_samples=100, seed=42)
        assert result["ASCI_p5"].min() >= 0.0
        assert result["ASCI_p95"].max() <= 1.0

    def test_n_samples_one(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.weight_bootstrap(n_samples=1, seed=42)
        assert len(result) == 6

    def test_invalid_n_samples(self, analyzer: SensitivityAnalyzer) -> None:
        with pytest.raises(ValueError, match="n_samples"):
            analyzer.weight_bootstrap(n_samples=0)

    def test_negative_sigma_rejected(self, analyzer: SensitivityAnalyzer) -> None:
        with pytest.raises(ValueError, match="sigma"):
            analyzer.weight_bootstrap(n_samples=10, sigma=-0.1)


# ---------------------------------------------------------------------------
# Descriptor-uncertainty bootstrap
# ---------------------------------------------------------------------------


class TestDescriptorUncertaintyBootstrap:
    def test_output_shape(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.descriptor_uncertainty_bootstrap(n_samples=50, seed=42)
        assert len(result) == 6
        for col in ("rank_median", "rank_p5", "rank_p95", "rank_mean", "rank_std",
                     "ASCI_median", "ASCI_p5", "ASCI_p95"):
            assert col in result.columns

    def test_reproducible_with_seed(self, analyzer: SensitivityAnalyzer) -> None:
        r1 = analyzer.descriptor_uncertainty_bootstrap(n_samples=80, seed=99)
        r2 = analyzer.descriptor_uncertainty_bootstrap(n_samples=80, seed=99)
        pd.testing.assert_frame_equal(r1, r2)

    def test_different_seeds_differ(self, analyzer: SensitivityAnalyzer) -> None:
        r1 = analyzer.descriptor_uncertainty_bootstrap(n_samples=200, seed=10)
        r2 = analyzer.descriptor_uncertainty_bootstrap(n_samples=200, seed=20)
        assert not np.allclose(r1["rank_mean"].to_numpy(), r2["rank_mean"].to_numpy())

    def test_rank_bounds(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.descriptor_uncertainty_bootstrap(n_samples=100, seed=42)
        assert result["rank_p5"].min() >= 1.0
        assert result["rank_p95"].max() <= 6.0

    def test_asci_in_unit_interval(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.descriptor_uncertainty_bootstrap(n_samples=100, seed=42)
        assert result["ASCI_median"].min() >= 0.0
        assert result["ASCI_p95"].max() <= 1.0

    def test_zero_sigma_columns_deterministic(self, her_config, her_df) -> None:
        """When all sigma values are 0, no perturbation happens."""
        her_df["dG_H_sigma"] = 0.0
        calc = ASCICalculator(her_config)
        sa = SensitivityAnalyzer(calc, her_df)
        result = sa.descriptor_uncertainty_bootstrap(n_samples=30, seed=42)
        assert result["rank_std"].max() == 0.0

    def test_no_uncertainty_columns_raises(self) -> None:
        cfg = ReactionConfig(
            name="TEST",
            pathway=None,
            equilibrium_potential=0.0,
            operating_conditions={"T_K": 298.15},
            pillars={
                "activity": PillarSpec(
                    name="activity",
                    descriptors=(DescriptorSpec(
                        name="x", units="eV", scoring="volcano_linear",
                        params={"x_star": 0.0, "sigma": 0.2},
                    ),),
                ),
                "stability": PillarSpec(
                    name="stability",
                    descriptors=(DescriptorSpec(
                        name="y", units="J/m^2", scoring="inverse_linear",
                        params={"x_min": 0.1, "x_max": 5.0},
                    ),),
                ),
                "cost": PillarSpec(
                    name="cost",
                    descriptors=(DescriptorSpec(
                        name="z", units="USD/kg", scoring="lower_is_better_log",
                        params={"x_min": 1.0, "x_max": 100000.0},
                    ),),
                ),
            },
        )
        df = pd.DataFrame({"x": [0.0, 0.1], "y": [1.0, 2.0], "z": [10, 100]})
        calc = ASCICalculator(cfg)
        sa = SensitivityAnalyzer(calc, df)
        with pytest.raises(ValueError, match="no descriptor has an uncertainty_column"):
            sa.descriptor_uncertainty_bootstrap(n_samples=10)

    def test_missing_sigma_column_raises(self, her_config: ReactionConfig) -> None:
        df = pd.DataFrame(
            {
                "dG_H": [-0.09, 0.0],
                "surface_energy": [2.0, 1.5],
                "cost_USD_per_kg": [32000, 18],
                "HHI": [5400, 1500],
            }
        )
        calc = ASCICalculator(her_config)
        sa = SensitivityAnalyzer(calc, df)
        with pytest.raises(ValueError, match="columns not in dataframe"):
            sa.descriptor_uncertainty_bootstrap(n_samples=10)

    def test_negative_sigma_values_rejected(self, her_config, her_df) -> None:
        her_df["dG_H_sigma"] = -1.0
        calc = ASCICalculator(her_config)
        sa = SensitivityAnalyzer(calc, her_df)
        with pytest.raises(ValueError, match="negative"):
            sa.descriptor_uncertainty_bootstrap(n_samples=10)

    def test_invalid_n_samples(self, analyzer: SensitivityAnalyzer) -> None:
        with pytest.raises(ValueError, match="n_samples"):
            analyzer.descriptor_uncertainty_bootstrap(n_samples=0)


# ---------------------------------------------------------------------------
# Scoring-range bootstrap
# ---------------------------------------------------------------------------


class TestScoringRangeBootstrap:
    def test_output_shape(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.scoring_range_bootstrap(n_samples=50, seed=42)
        assert len(result) == 6
        for col in ("rank_median", "rank_p5", "rank_p95", "rank_mean", "rank_std",
                     "ASCI_median", "ASCI_p5", "ASCI_p95"):
            assert col in result.columns

    def test_reproducible_with_seed(self, analyzer: SensitivityAnalyzer) -> None:
        r1 = analyzer.scoring_range_bootstrap(n_samples=80, seed=99)
        r2 = analyzer.scoring_range_bootstrap(n_samples=80, seed=99)
        pd.testing.assert_frame_equal(r1, r2)

    def test_different_seeds_differ(self, analyzer: SensitivityAnalyzer) -> None:
        r1 = analyzer.scoring_range_bootstrap(n_samples=200, seed=1)
        r2 = analyzer.scoring_range_bootstrap(n_samples=200, seed=2)
        assert not np.allclose(r1["rank_mean"].to_numpy(), r2["rank_mean"].to_numpy())

    def test_zero_sigma_deterministic(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.scoring_range_bootstrap(n_samples=30, sigma=0.0, seed=42)
        assert result["rank_std"].max() == 0.0

    def test_rank_bounds(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.scoring_range_bootstrap(n_samples=100, seed=42)
        assert result["rank_p5"].min() >= 1.0
        assert result["rank_p95"].max() <= 6.0

    def test_asci_in_unit_interval(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.scoring_range_bootstrap(n_samples=100, seed=42)
        assert result["ASCI_p5"].min() >= 0.0
        assert result["ASCI_p95"].max() <= 1.0

    def test_no_matching_params_raises(self) -> None:
        cfg = ReactionConfig(
            name="TEST",
            pathway=None,
            equilibrium_potential=0.0,
            operating_conditions={"T_K": 298.15},
            pillars={
                "activity": PillarSpec(
                    name="activity",
                    descriptors=(DescriptorSpec(
                        name="x", units="eV", scoring="volcano_linear",
                        params={"x_star": 0.0, "sigma": 0.2},
                    ),),
                ),
                "stability": PillarSpec(
                    name="stability",
                    descriptors=(DescriptorSpec(
                        name="y", units="eV", scoring="volcano_gaussian",
                        params={"x_star": 1.0, "sigma": 0.3},
                    ),),
                ),
                "cost": PillarSpec(
                    name="cost",
                    descriptors=(DescriptorSpec(
                        name="z", units="eV", scoring="volcano_linear",
                        params={"x_star": 0.5, "sigma": 0.2},
                    ),),
                ),
            },
        )
        df = pd.DataFrame({"x": [0.0, 0.1], "y": [1.0, 0.9], "z": [0.5, 0.6]})
        calc = ASCICalculator(cfg)
        sa = SensitivityAnalyzer(calc, df)
        with pytest.raises(ValueError, match="no descriptor has params matching"):
            sa.scoring_range_bootstrap(n_samples=10)

    def test_custom_params_to_perturb(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.scoring_range_bootstrap(
            n_samples=50, params_to_perturb=("sigma",), seed=42
        )
        assert len(result) == 6
        assert result["rank_std"].sum() > 0  # some variation should occur

    def test_invalid_n_samples(self, analyzer: SensitivityAnalyzer) -> None:
        with pytest.raises(ValueError, match="n_samples"):
            analyzer.scoring_range_bootstrap(n_samples=0)

    def test_negative_sigma_rejected(self, analyzer: SensitivityAnalyzer) -> None:
        with pytest.raises(ValueError, match="sigma"):
            analyzer.scoring_range_bootstrap(n_samples=10, sigma=-0.1)

    def test_n_samples_one(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.scoring_range_bootstrap(n_samples=1, seed=42)
        assert len(result) == 6


# ---------------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------------


class TestConstructorValidation:
    def test_wrong_calculator_type(self, her_df: pd.DataFrame) -> None:
        with pytest.raises(TypeError, match="ASCICalculator"):
            SensitivityAnalyzer("not a calculator", her_df)

    def test_wrong_df_type(self, her_config: ReactionConfig) -> None:
        calc = ASCICalculator(her_config)
        with pytest.raises(TypeError, match="DataFrame"):
            SensitivityAnalyzer(calc, "not a dataframe")

    def test_missing_required_column(self, her_config: ReactionConfig) -> None:
        df = pd.DataFrame({"dG_H": [0.0], "surface_energy": [1.0]})
        calc = ASCICalculator(her_config)
        with pytest.raises(KeyError, match="missing required"):
            SensitivityAnalyzer(calc, df)


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------


class TestSampleWeights:
    def test_weights_sum_to_one(self) -> None:
        rng = np.random.default_rng(42)
        base = np.array([1 / 3, 1 / 3, 1 / 3])
        for _ in range(100):
            w = SensitivityAnalyzer._sample_weights(rng, base, sigma=0.1)
            assert abs(w.sum() - 1.0) < 1e-12
            assert (w >= 0).all()

    def test_zero_sigma_returns_base(self) -> None:
        rng = np.random.default_rng(42)
        base = np.array([0.4, 0.3, 0.3])
        w = SensitivityAnalyzer._sample_weights(rng, base, sigma=0.0)
        np.testing.assert_array_equal(w, base)


# ---------------------------------------------------------------------------
# Selection probability (top-k)
# ---------------------------------------------------------------------------


class TestSelectionProbability:
    def test_columns_added_per_k(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.weight_bootstrap(n_samples=100, seed=42, top_k=(1, 3))
        assert "prob_top1" in result.columns
        assert "prob_top3" in result.columns

    def test_default_adds_no_columns(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.weight_bootstrap(n_samples=50, seed=42)
        assert not [c for c in result.columns if c.startswith("prob_top")]

    def test_probabilities_in_unit_interval(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.weight_bootstrap(n_samples=200, seed=42, top_k=(1, 3, 5))
        for k in (1, 3, 5):
            col = result[f"prob_top{k}"]
            assert col.min() >= 0.0 and col.max() <= 1.0

    def test_monotonic_in_k(self, analyzer: SensitivityAnalyzer) -> None:
        # A larger k is a looser threshold, so the probability can only rise.
        result = analyzer.weight_bootstrap(n_samples=200, seed=42, top_k=(3, 5))
        assert (result["prob_top5"] >= result["prob_top3"] - 1e-12).all()

    def test_k_at_or_above_n_is_certain(self, analyzer: SensitivityAnalyzer) -> None:
        # Every one of the six catalysts is within the top six by construction.
        result = analyzer.weight_bootstrap(n_samples=100, seed=42, top_k=(6,))
        np.testing.assert_allclose(result["prob_top6"].to_numpy(), 1.0)

    def test_available_in_descriptor_bootstrap(self, analyzer: SensitivityAnalyzer) -> None:
        result = analyzer.descriptor_uncertainty_bootstrap(
            n_samples=100, seed=42, top_k=(3,)
        )
        assert result["prob_top3"].between(0.0, 1.0).all()

    def test_available_in_scoring_range_bootstrap(
        self, analyzer: SensitivityAnalyzer
    ) -> None:
        result = analyzer.scoring_range_bootstrap(n_samples=100, seed=42, top_k=(3,))
        assert "prob_top3" in result.columns

    def test_invalid_k_rejected(self, analyzer: SensitivityAnalyzer) -> None:
        with pytest.raises(ValueError, match="top_k"):
            analyzer.weight_bootstrap(n_samples=10, seed=42, top_k=(0,))
