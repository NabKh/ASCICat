"""Integration tests for ``ascicat.calculator.ASCICalculator``.

These exercise the full pipeline: column validation, scoring, aggregation,
guards, weighting, ranking, NaN handling, and result column structure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ascicat.calculator import ASCICalculator
from ascicat.legacy import upgrade_legacy_config
from ascicat.spec import DescriptorSpec, PillarSpec, ReactionConfig
from tests._legacy_mocks import legacy_her_mock as _legacy_her_mock

# ---------------------------------------------------------------------------
# Fixtures specific to this test module
# ---------------------------------------------------------------------------


@pytest.fixture
def her_config() -> ReactionConfig:
    """A multi-descriptor HER config built via the legacy adapter from the legacy single-descriptor HER config."""
    return upgrade_legacy_config(_legacy_her_mock())


@pytest.fixture
def her_config_multi() -> ReactionConfig:
    """A two-descriptor activity pillar (ΔG + log i₀), one-descriptor
    stability and cost. Exercises the multi-descriptor path."""
    return ReactionConfig(
        name="HER",
        pathway=None,
        equilibrium_potential=0.0,
        operating_conditions={"T_K": 298.15},
        pillars={
            "activity": PillarSpec(
                name="activity",
                descriptors=(
                    DescriptorSpec(
                        name="dG_H",
                        units="eV",
                        scoring="volcano_linear",
                        params={"x_star": 0.0, "sigma": 0.15},
                    ),
                    DescriptorSpec(
                        name="i0",
                        units="A/cm^2",
                        scoring="volcano_log",
                        params={"x_star": 1e-3, "sigma": 1.0},
                    ),
                ),
                aggregator="weighted_sum",
                aggregator_weights=(0.6, 0.4),
            ),
            "stability": PillarSpec(
                name="stability",
                descriptors=(
                    DescriptorSpec(
                        name="surface_energy",
                        units="J/m^2",
                        scoring="inverse_linear",
                        params={"x_min": 0.5, "x_max": 2.5},
                    ),
                ),
            ),
            "cost": PillarSpec(
                name="cost",
                descriptors=(
                    DescriptorSpec(
                        name="cost_USD_per_kg",
                        units="USD/kg",
                        scoring="lower_is_better_log",
                        params={"x_min": 1.0, "x_max": 100_000.0},
                    ),
                ),
            ),
        },
    )


@pytest.fixture
def her_with_pourbaix_guard() -> ReactionConfig:
    """HER config where the stability pillar has γ as the descriptor and a
    bulk-Pourbaix binary guard."""
    return ReactionConfig(
        name="HER",
        pathway=None,
        equilibrium_potential=0.0,
        operating_conditions={"U_op_V_RHE": 0.0, "pH_op": 0.0},
        pillars={
            "activity": PillarSpec(
                name="activity",
                descriptors=(
                    DescriptorSpec(
                        name="dG_H",
                        units="eV",
                        scoring="volcano_linear",
                        params={"x_star": 0.0, "sigma": 0.15},
                    ),
                ),
            ),
            "stability": PillarSpec(
                name="stability",
                descriptors=(
                    DescriptorSpec(
                        name="surface_energy",
                        units="J/m^2",
                        scoring="inverse_linear",
                        params={"x_min": 0.5, "x_max": 2.5},
                    ),
                ),
                guards=(
                    DescriptorSpec(
                        name="dG_pbx_at_0V_pH0",
                        units="eV/atom",
                        scoring="binary_guard",
                        params={"predicate": "<=", "threshold": 0.0},
                    ),
                ),
            ),
            "cost": PillarSpec(
                name="cost",
                descriptors=(
                    DescriptorSpec(
                        name="cost_USD_per_kg",
                        units="USD/kg",
                        scoring="lower_is_better_log",
                        params={"x_min": 1.0, "x_max": 100_000.0},
                    ),
                ),
            ),
        },
    )


# ---------------------------------------------------------------------------
# Construction validation
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_calculator_holds_config(self, her_config: ReactionConfig) -> None:
        calc = ASCICalculator(her_config)
        assert calc.config is her_config

    def test_non_config_input_rejected(self) -> None:
        with pytest.raises(TypeError, match="ReactionConfig"):
            ASCICalculator({"name": "HER"})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Input dataframe validation
# ---------------------------------------------------------------------------


class TestDataFrameValidation:
    def test_missing_column_raises(
        self, her_config: ReactionConfig, synthetic_her_dataset: pd.DataFrame
    ) -> None:
        calc = ASCICalculator(her_config)
        df = synthetic_her_dataset.drop(columns=["surface_energy"])
        # adapter uses 'DFT_ads_E', not 'dG_H' - give it that column at least
        df = df.rename(columns={"dG_H": "DFT_ads_E"})
        df = df.rename(columns={"cost_USD_per_kg": "Cost"})
        with pytest.raises(KeyError, match="missing required"):
            calc.rank(df)

    def test_non_dataframe_input_rejected(
        self, her_config: ReactionConfig
    ) -> None:
        calc = ASCICalculator(her_config)
        with pytest.raises(TypeError, match="DataFrame"):
            calc.rank({"x": [1, 2]})  # type: ignore[arg-type]

    def test_empty_dataframe_rejected(
        self, her_config: ReactionConfig
    ) -> None:
        calc = ASCICalculator(her_config)
        cols = her_config.all_required_columns()
        empty = pd.DataFrame({c: [] for c in cols})
        with pytest.raises(ValueError, match="empty"):
            calc.rank(empty)


# ---------------------------------------------------------------------------
# Single-descriptor pipeline (legacy, via legacy adapter)
# ---------------------------------------------------------------------------


class TestSingleDescriptorPipeline:
    """Use the legacy-adapter HER config on a legacy dataframe."""

    @pytest.fixture
    def df_legacy_layout(self, synthetic_her_dataset: pd.DataFrame) -> pd.DataFrame:
        """Synthetic data using legacy single-descriptor column conventions."""
        return synthetic_her_dataset.rename(
            columns={"dG_H": "DFT_ads_E", "cost_USD_per_kg": "Cost"}
        )

    def test_output_has_expected_columns(
        self, her_config: ReactionConfig, df_legacy_layout: pd.DataFrame
    ) -> None:
        out = ASCICalculator(her_config).rank(df_legacy_layout)
        for col in (
            "s_DFT_ads_E",
            "s_surface_energy",
            "s_Cost",
            "S_activity",
            "S_stability",
            "S_cost",
            "ASCI_score",
            "rank",
        ):
            assert col in out.columns, f"missing output column: {col}"

    def test_output_preserves_input_rows(
        self, her_config: ReactionConfig, df_legacy_layout: pd.DataFrame
    ) -> None:
        out = ASCICalculator(her_config).rank(df_legacy_layout)
        assert len(out) == len(df_legacy_layout)
        # every original column is preserved
        for col in df_legacy_layout.columns:
            assert col in out.columns

    def test_pillar_score_in_unit_interval(
        self, her_config: ReactionConfig, df_legacy_layout: pd.DataFrame
    ) -> None:
        out = ASCICalculator(her_config).rank(df_legacy_layout)
        for col in ("S_activity", "S_stability", "S_cost", "ASCI_score"):
            finite = out[col].dropna()
            assert ((finite >= 0.0) & (finite <= 1.0)).all(), col

    def test_rank_is_one_based_descending(
        self, her_config: ReactionConfig, df_legacy_layout: pd.DataFrame
    ) -> None:
        out = ASCICalculator(her_config).rank(df_legacy_layout)
        # the catalyst with the highest ASCI gets rank 1
        best_idx = out["ASCI_score"].idxmax()
        assert out.loc[best_idx, "rank"] == 1

    def test_include_descriptor_scores_false_drops_intermediate_cols(
        self, her_config: ReactionConfig, df_legacy_layout: pd.DataFrame
    ) -> None:
        out = ASCICalculator(her_config).rank(
            df_legacy_layout, include_descriptor_scores=False
        )
        assert "s_DFT_ads_E" not in out.columns
        assert "S_activity" not in out.columns
        # but ASCI_score and rank stay
        assert "ASCI_score" in out.columns
        assert "rank" in out.columns

    def test_reproducibility(
        self, her_config: ReactionConfig, df_legacy_layout: pd.DataFrame
    ) -> None:
        calc = ASCICalculator(her_config)
        a = calc.rank(df_legacy_layout)
        b = calc.rank(df_legacy_layout)
        pd.testing.assert_frame_equal(a, b)

    def test_weights_override(
        self, her_config: ReactionConfig, df_legacy_layout: pd.DataFrame
    ) -> None:
        calc = ASCICalculator(her_config)
        equal = calc.rank(df_legacy_layout)["ASCI_score"].to_numpy()
        skewed = calc.rank(
            df_legacy_layout, weights=(1.0, 0.0, 0.0)
        )["ASCI_score"].to_numpy()
        # all-activity ASCI = activity pillar score
        s_act = calc.rank(df_legacy_layout)["S_activity"].to_numpy()
        np.testing.assert_allclose(skewed, s_act)
        assert not np.allclose(equal, skewed)

    def test_invalid_weights_override(
        self, her_config: ReactionConfig, df_legacy_layout: pd.DataFrame
    ) -> None:
        calc = ASCICalculator(her_config)
        with pytest.raises(ValueError, match="sum to 1"):
            calc.rank(df_legacy_layout, weights=(0.5, 0.5, 0.5))


# ---------------------------------------------------------------------------
# Multi-descriptor pillar
# ---------------------------------------------------------------------------


class TestMultiDescriptor:
    @pytest.fixture
    def df_multi(self) -> pd.DataFrame:
        # add an i0 column for the second activity descriptor
        return pd.DataFrame(
            {
                "name": ["A", "B", "C"],
                "dG_H": [0.0, -0.30, 0.30],
                "i0": [1e-3, 1e-5, 1e-5],  # A is best, B and C are bad
                "surface_energy": [1.0, 1.0, 1.0],
                "cost_USD_per_kg": [10.0, 10.0, 10.0],
            }
        )

    def test_multi_descriptor_aggregation_runs(
        self, her_config_multi: ReactionConfig, df_multi: pd.DataFrame
    ) -> None:
        out = ASCICalculator(her_config_multi).rank(df_multi)
        assert "s_dG_H" in out.columns
        assert "s_i0" in out.columns
        assert "S_activity" in out.columns

    def test_multi_descriptor_weights_apply(
        self, her_config_multi: ReactionConfig, df_multi: pd.DataFrame
    ) -> None:
        out = ASCICalculator(her_config_multi).rank(df_multi)
        # With dG_H weight 0.6 and i0 weight 0.4, weighted_sum:
        # A: 0.6 * 1.0 + 0.4 * 1.0 = 1.0
        # B: 0.6 * 0.0 + 0.4 * exp(-0.5*4) ≈ 0.4 * 0.135 ≈ 0.054
        # C: 0.6 * 0.0 + 0.4 * exp(-0.5*4) ≈ 0.054
        np.testing.assert_allclose(out["S_activity"].iloc[0], 1.0, atol=1e-6)
        assert out["S_activity"].iloc[1] < 0.1
        assert out["S_activity"].iloc[2] < 0.1


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------


class TestGuards:
    @pytest.fixture
    def df_with_pourbaix(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "name": ["stable", "borderline", "unstable"],
                "dG_H": [0.0, 0.0, 0.0],
                "surface_energy": [1.0, 1.0, 1.0],
                "dG_pbx_at_0V_pH0": [-0.5, 0.0, 0.5],  # negative=stable, pos=fails
                "cost_USD_per_kg": [10.0, 10.0, 10.0],
            }
        )

    def test_guard_zeros_failing_pillar(
        self,
        her_with_pourbaix_guard: ReactionConfig,
        df_with_pourbaix: pd.DataFrame,
    ) -> None:
        out = ASCICalculator(her_with_pourbaix_guard).rank(df_with_pourbaix)
        # passes: ≤ 0 → stability score unchanged
        assert out.loc[0, "S_stability"] > 0.5  # γ=1.0 → ~0.75
        # borderline: ΔG_pbx = 0.0 → predicate <= 0 holds → guard score = 1
        assert out.loc[1, "S_stability"] > 0.5
        # unstable: ΔG_pbx = 0.5 → guard score = 0 → S_stability = 0
        assert out.loc[2, "S_stability"] == 0.0

    def test_guard_score_column_emitted(
        self,
        her_with_pourbaix_guard: ReactionConfig,
        df_with_pourbaix: pd.DataFrame,
    ) -> None:
        out = ASCICalculator(her_with_pourbaix_guard).rank(df_with_pourbaix)
        assert "g_dG_pbx_at_0V_pH0" in out.columns
        assert list(out["g_dG_pbx_at_0V_pH0"].astype(float)) == pytest.approx(
            [1.0, 1.0, 0.0]
        )

    def test_soft_guard_penalises_not_zeros(
        self, df_with_pourbaix: pd.DataFrame
    ) -> None:
        """fails_score=0.3 produces a soft penalty rather than hard zero."""
        cfg = ReactionConfig(
            name="HER",
            pathway=None,
            equilibrium_potential=0.0,
            operating_conditions={},
            pillars={
                "activity": PillarSpec(
                    name="activity",
                    descriptors=(
                        DescriptorSpec(
                            name="dG_H",
                            units="eV",
                            scoring="volcano_linear",
                            params={"x_star": 0.0, "sigma": 0.15},
                        ),
                    ),
                ),
                "stability": PillarSpec(
                    name="stability",
                    descriptors=(
                        DescriptorSpec(
                            name="surface_energy",
                            units="J/m^2",
                            scoring="inverse_linear",
                            params={"x_min": 0.5, "x_max": 2.5},
                        ),
                    ),
                    guards=(
                        DescriptorSpec(
                            name="dG_pbx_at_0V_pH0",
                            units="eV/atom",
                            scoring="binary_guard",
                            params={
                                "predicate": "<=",
                                "threshold": 0.0,
                                "passes_score": 1.0,
                                "fails_score": 0.3,
                            },
                        ),
                    ),
                ),
                "cost": PillarSpec(
                    name="cost",
                    descriptors=(
                        DescriptorSpec(
                            name="cost_USD_per_kg",
                            units="USD/kg",
                            scoring="lower_is_better_log",
                            params={"x_min": 1.0, "x_max": 100_000.0},
                        ),
                    ),
                ),
            },
        )
        out = ASCICalculator(cfg).rank(df_with_pourbaix)
        # baseline stability score for γ=1.0 in [0.5, 2.5] = (2.5-1.0)/2.0 = 0.75
        # passes: 0.75 * 1.0 = 0.75
        # fails: 0.75 * 0.3 = 0.225
        assert out.loc[0, "S_stability"] == pytest.approx(0.75)
        assert out.loc[1, "S_stability"] == pytest.approx(0.75)
        assert out.loc[2, "S_stability"] == pytest.approx(0.225)


# ---------------------------------------------------------------------------
# NaN handling and ranking
# ---------------------------------------------------------------------------


class TestNanHandling:
    @pytest.fixture
    def df_with_nans(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "name": ["good", "missing_act", "missing_cost"],
                "DFT_ads_E": [-0.27, np.nan, -0.27],
                "surface_energy": [1.0, 1.0, 1.0],
                "Cost": [10.0, 10.0, np.nan],
            }
        )

    def test_nan_input_propagates_to_asci(
        self, her_config: ReactionConfig, df_with_nans: pd.DataFrame
    ) -> None:
        out = ASCICalculator(her_config).rank(df_with_nans)
        assert pd.notna(out.loc[0, "ASCI_score"])
        assert pd.isna(out.loc[1, "ASCI_score"])
        assert pd.isna(out.loc[2, "ASCI_score"])

    def test_nan_rows_get_na_rank(
        self, her_config: ReactionConfig, df_with_nans: pd.DataFrame
    ) -> None:
        out = ASCICalculator(her_config).rank(df_with_nans)
        assert out.loc[0, "rank"] == 1
        assert pd.isna(out.loc[1, "rank"])
        assert pd.isna(out.loc[2, "rank"])

    def test_rank_dtype_is_nullable_integer(
        self, her_config: ReactionConfig, df_with_nans: pd.DataFrame
    ) -> None:
        out = ASCICalculator(her_config).rank(df_with_nans)
        assert out["rank"].dtype == "Int64"


# ---------------------------------------------------------------------------
# Lower-level API
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Regression tests for issues caught by manual stress probes after
    first-pass pytest green."""

    def test_duplicate_index_does_not_break_ranking(
        self, her_config: ReactionConfig
    ) -> None:
        """If the input dataframe has duplicate index values, pandas
        label-alignment used to produce wrong ranks. The fix returns a
        positional ``pd.array`` from ``_compute_rank`` so assignment is
        index-agnostic."""
        df = pd.DataFrame(
            {
                "name": ["Pt", "Au"],
                "DFT_ads_E": [-0.27, 0.30],
                "surface_energy": [2.49, 1.51],
                "Cost": [32_000.0, 60_000.0],
            },
            index=[0, 0],  # deliberately duplicated
        )
        out = ASCICalculator(her_config).rank(df)
        # ranks must be 1, 2 (best first), not both 1
        ranks = list(out["rank"].astype(int))
        assert sorted(ranks) == [1, 2]

    def test_descriptor_named_like_reserved_column_rejected(self) -> None:
        """A descriptor named `'ASCI_score'` would have its input data
        silently overwritten by the calculator's output. Reject at config
        construction time instead."""
        cfg = ReactionConfig(
            name="X",
            pathway=None,
            equilibrium_potential=0.0,
            operating_conditions={},
            pillars={
                "activity": PillarSpec(
                    name="activity",
                    descriptors=(
                        DescriptorSpec(
                            name="ASCI_score",  # <-- conflicts with output
                            units="eV",
                            scoring="volcano_linear",
                            params={"x_star": 0.0, "sigma": 1.0},
                        ),
                    ),
                ),
                "stability": PillarSpec(
                    name="stability",
                    descriptors=(
                        DescriptorSpec(
                            name="surface_energy",
                            units="J/m^2",
                            scoring="inverse_linear",
                            params={"x_min": 0.5, "x_max": 2.5},
                        ),
                    ),
                ),
                "cost": PillarSpec(
                    name="cost",
                    descriptors=(
                        DescriptorSpec(
                            name="cost",
                            units="$/kg",
                            scoring="lower_is_better_log",
                            params={"x_min": 1.0, "x_max": 100.0},
                        ),
                    ),
                ),
            },
        )
        with pytest.raises(ValueError, match="reserved output columns"):
            ASCICalculator(cfg)

    def test_other_reserved_collisions_rejected(self) -> None:
        for name in ("rank", "S_activity", "S_stability", "S_cost"):
            cfg = ReactionConfig(
                name="X",
                pathway=None,
                equilibrium_potential=0.0,
                operating_conditions={},
                pillars={
                    "activity": PillarSpec(
                        name="activity",
                        descriptors=(
                            DescriptorSpec(
                                name=name,
                                units="x",
                                scoring="volcano_linear",
                                params={"x_star": 0.0, "sigma": 1.0},
                            ),
                        ),
                    ),
                    "stability": PillarSpec(
                        name="stability",
                        descriptors=(
                            DescriptorSpec(
                                name="surface_energy",
                                units="J/m^2",
                                scoring="inverse_linear",
                                params={"x_min": 0.5, "x_max": 2.5},
                            ),
                        ),
                    ),
                    "cost": PillarSpec(
                        name="cost",
                        descriptors=(
                            DescriptorSpec(
                                name="cost",
                                units="$/kg",
                                scoring="lower_is_better_log",
                                params={"x_min": 1.0, "x_max": 100.0},
                            ),
                        ),
                    ),
                },
            )
            with pytest.raises(ValueError, match="reserved"):
                ASCICalculator(cfg)


class TestLowerLevelAPI:
    def test_score_descriptor_returns_array(
        self, her_config: ReactionConfig, synthetic_her_dataset: pd.DataFrame
    ) -> None:
        df = synthetic_her_dataset.rename(
            columns={"dG_H": "DFT_ads_E", "cost_USD_per_kg": "Cost"}
        )
        calc = ASCICalculator(her_config)
        s = calc.score_descriptor(df, her_config.activity.descriptors[0])
        assert s.shape == (len(df),)
        assert ((s >= 0) & (s <= 1)).all()

    def test_score_pillar_returns_array(
        self, her_config: ReactionConfig, synthetic_her_dataset: pd.DataFrame
    ) -> None:
        df = synthetic_her_dataset.rename(
            columns={"dG_H": "DFT_ads_E", "cost_USD_per_kg": "Cost"}
        )
        calc = ASCICalculator(her_config)
        s = calc.score_pillar(df, her_config.activity)
        assert s.shape == (len(df),)

    def test_asci_score_only_returns_array(
        self, her_config: ReactionConfig, synthetic_her_dataset: pd.DataFrame
    ) -> None:
        df = synthetic_her_dataset.rename(
            columns={"dG_H": "DFT_ads_E", "cost_USD_per_kg": "Cost"}
        )
        calc = ASCICalculator(her_config)
        a = calc.asci_score(df)
        b = calc.rank(df)["ASCI_score"].to_numpy()
        np.testing.assert_allclose(a, b)
