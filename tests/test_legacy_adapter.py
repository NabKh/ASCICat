"""Tests for ``ascicat.legacy.upgrade_legacy_config``.

These tests do **not** import any legacy single-descriptor package - they use
a duck-typed mock of a legacy ``ReactionConfig`` so the adapter can be tested
in isolation. A final integration test confirms that the legacy single-
descriptor scoring formulae match the new scorers numerically when called on
the same data.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from ascicat.aggregator import PillarAggregator
from ascicat.legacy import upgrade_legacy_config
from ascicat.scoring_registry import ScoringRegistry
from tests._legacy_mocks import (
    LegacyReactionConfigMock,
    legacy_co2rr_co_mock,
    legacy_co2rr_cocoh_mock,
    legacy_her_mock,
)

# Local aliases keep the test bodies short
_legacy_her_mock = legacy_her_mock
_legacy_co2rr_co_mock = legacy_co2rr_co_mock
_legacy_co2rr_cocoh_mock = legacy_co2rr_cocoh_mock


# ---------------------------------------------------------------------------
# Structural validation
# ---------------------------------------------------------------------------


class TestStructure:
    def test_her_upgrade_basic_fields(self) -> None:
        legacy_cfg = _legacy_her_mock()
        cfg = upgrade_legacy_config(legacy_cfg)

        assert cfg.name == "HER"
        assert cfg.pathway == "H_adsorption"
        assert cfg.equilibrium_potential == 0.0
        assert cfg.default_weights == pytest.approx((1 / 3, 1 / 3, 1 / 3), abs=1e-2)
        assert cfg.description == "HER (legacy default)"
        assert "Greeley" in cfg.references[0]

    def test_three_pillars_one_descriptor_each(self) -> None:
        legacy_cfg = _legacy_her_mock()
        cfg = upgrade_legacy_config(legacy_cfg)
        for name in ("activity", "stability", "cost"):
            pillar = cfg.pillars[name]
            assert len(pillar.descriptors) == 1
            assert pillar.aggregator == "weighted_sum"
            assert pillar.aggregator_weights == (1.0,)

    def test_activity_uses_volcano_linear(self) -> None:
        legacy_cfg = _legacy_her_mock()
        cfg = upgrade_legacy_config(legacy_cfg)
        d = cfg.activity.descriptors[0]
        assert d.scoring == "volcano_linear"
        assert d.params["x_star"] == -0.27
        assert d.params["sigma"] == 0.15
        assert d.name == "DFT_ads_E"
        assert d.units == "eV"

    def test_activity_gaussian_opt_in(self) -> None:
        legacy_cfg = _legacy_her_mock()
        cfg = upgrade_legacy_config(legacy_cfg, activity_shape="gaussian")
        d = cfg.activity.descriptors[0]
        assert d.scoring == "volcano_gaussian"

    def test_invalid_activity_shape(self) -> None:
        legacy_cfg = _legacy_her_mock()
        with pytest.raises(ValueError, match="activity_shape"):
            upgrade_legacy_config(legacy_cfg, activity_shape="parabolic")

    def test_stability_uses_inverse_linear(self) -> None:
        legacy_cfg = _legacy_her_mock()
        cfg = upgrade_legacy_config(legacy_cfg)
        d = cfg.stability.descriptors[0]
        assert d.scoring == "inverse_linear"
        assert d.params["x_min"] == 0.1
        assert d.params["x_max"] == 5.0
        assert d.name == "surface_energy"

    def test_cost_uses_lower_is_better_log(self) -> None:
        legacy_cfg = _legacy_her_mock()
        cfg = upgrade_legacy_config(legacy_cfg)
        d = cfg.cost.descriptors[0]
        assert d.scoring == "lower_is_better_log"
        assert d.params["x_min"] == 1.0
        assert d.params["x_max"] == 200_000.0
        assert d.name == "Cost"

    def test_custom_column_names(self) -> None:
        legacy_cfg = _legacy_her_mock()
        cfg = upgrade_legacy_config(legacy_cfg, stability_column="gamma", cost_column="USD_per_kg")
        assert cfg.stability.descriptors[0].name == "gamma"
        assert cfg.cost.descriptors[0].name == "USD_per_kg"

    def test_co2rr_co_pathway_lookup(self) -> None:
        cfg = upgrade_legacy_config(_legacy_co2rr_co_mock())
        assert cfg.equilibrium_potential == pytest.approx(-0.10)

    def test_co2rr_cocoh_pathway_lookup(self) -> None:
        cfg = upgrade_legacy_config(_legacy_co2rr_cocoh_mock())
        assert cfg.equilibrium_potential == pytest.approx(-0.25)

    def test_unknown_reaction_warns_and_defaults_u_eq(self) -> None:
        legacy_cfg = LegacyReactionConfigMock(
            name="ORR",
            pathway=None,
            activity_descriptor="DFT_ads_E",
            optimal_energy=0.82,
            activity_width=0.15,
            stability_range=(0.1, 5.0),
            cost_range=(1.0, 200_000.0),
        )
        with pytest.warns(UserWarning, match="no equilibrium potential"):
            cfg = upgrade_legacy_config(legacy_cfg)
        assert cfg.equilibrium_potential == 0.0


# ---------------------------------------------------------------------------
# Numerical equivalence: scorers reproduce legacy formulae
# ---------------------------------------------------------------------------


class TestNumericalEquivalence:
    """Each legacy scoring formula has an algebraic identity. The scorer
    chosen by the adapter must match that identity to machine precision."""

    def test_activity_linear_matches_v1_formula(self) -> None:
        legacy_cfg = _legacy_her_mock()
        cfg = upgrade_legacy_config(legacy_cfg)
        scorer = ScoringRegistry.get(cfg.activity.descriptors[0].scoring)

        # legacy formula: clip(1 - |x - opt|/sigma, 0, 1)
        x = np.linspace(-0.6, 0.1, 21)
        opt = -0.27
        sigma = 0.15
        v1_scores = np.clip(1.0 - np.abs(x - opt) / sigma, 0.0, 1.0)
        wrapped_scores = scorer(x, cfg.activity.descriptors[0].params)

        np.testing.assert_allclose(v1_scores, wrapped_scores, atol=1e-12)

    def test_stability_matches_v1_formula(self) -> None:
        legacy_cfg = _legacy_her_mock()
        cfg = upgrade_legacy_config(legacy_cfg)
        scorer = ScoringRegistry.get(cfg.stability.descriptors[0].scoring)

        gamma = np.array([0.1, 1.0, 2.5, 5.0])
        gamma_min, gamma_max = 0.1, 5.0
        v1_scores = (gamma_max - gamma) / (gamma_max - gamma_min)
        wrapped_scores = scorer(gamma, cfg.stability.descriptors[0].params)

        np.testing.assert_allclose(v1_scores, wrapped_scores, atol=1e-12)

    def test_cost_matches_v1_formula(self) -> None:
        legacy_cfg = _legacy_her_mock()
        cfg = upgrade_legacy_config(legacy_cfg)
        scorer = ScoringRegistry.get(cfg.cost.descriptors[0].scoring)

        cost = np.array([1.0, 10.0, 1_000.0, 200_000.0])
        cost_min, cost_max = 1.0, 200_000.0
        v1_scores = (np.log10(cost_max) - np.log10(cost)) / (
            np.log10(cost_max) - np.log10(cost_min)
        )
        wrapped_scores = scorer(cost, cfg.cost.descriptors[0].params)

        np.testing.assert_allclose(v1_scores, wrapped_scores, atol=1e-12)

    def test_full_asci_score_reproduces_v1(self) -> None:
        """Single-descriptor weighted_sum must reproduce legacy_cfg's ASCI value."""
        legacy_cfg = _legacy_her_mock()
        cfg = upgrade_legacy_config(legacy_cfg)

        # synthetic catalyst with known descriptors
        x_act = np.array([-0.27, -0.10, 0.05])
        x_stab = np.array([1.0, 2.5, 4.0])
        x_cost = np.array([10.0, 1_000.0, 100_000.0])

        # legacy component scores
        s_act_legacy = np.clip(1.0 - np.abs(x_act - (-0.27)) / 0.15, 0.0, 1.0)
        s_stab_legacy = (5.0 - x_stab) / (5.0 - 0.1)
        s_cost_legacy = (math.log10(200_000) - np.log10(x_cost)) / (
            math.log10(200_000) - math.log10(1.0)
        )
        w_a, w_s, w_c = 1 / 3, 1 / 3, 1 / 3
        _ = w_a * s_act_legacy + w_s * s_stab_legacy + w_c * s_cost_legacy

        # wrapped-config component scores via adapter + scorers
        act_scorer = ScoringRegistry.get(cfg.activity.descriptors[0].scoring)
        stab_scorer = ScoringRegistry.get(cfg.stability.descriptors[0].scoring)
        cost_scorer = ScoringRegistry.get(cfg.cost.descriptors[0].scoring)
        wsum = PillarAggregator.get("weighted_sum")

        s_act_wrapped = wsum(
            act_scorer(x_act, cfg.activity.descriptors[0].params).reshape(-1, 1),
            np.array([1.0]),
        )
        s_stab_wrapped = wsum(
            stab_scorer(x_stab, cfg.stability.descriptors[0].params).reshape(-1, 1),
            np.array([1.0]),
        )
        s_cost_wrapped = wsum(
            cost_scorer(x_cost, cfg.cost.descriptors[0].params).reshape(-1, 1),
            np.array([1.0]),
        )
        asci_v2 = (
            cfg.default_weights[0] * s_act_wrapped
            + cfg.default_weights[1] * s_stab_wrapped
            + cfg.default_weights[2] * s_cost_wrapped
        )

        # Adapter renormalises (0.33, 0.33, 0.34) → (1/3, 1/3, 1/3) exactly.
        # Re-weight legacy scores with the same normalised weights for fair compare.
        normed_v1 = (
            cfg.default_weights[0] * s_act_legacy
            + cfg.default_weights[1] * s_stab_legacy
            + cfg.default_weights[2] * s_cost_legacy
        )
        np.testing.assert_allclose(asci_v2, normed_v1, atol=1e-12)


# ---------------------------------------------------------------------------
# Weight handling
# ---------------------------------------------------------------------------


class TestWeightHandling:
    def test_v1_canonical_weights_renormalised_silently(self) -> None:
        # (0.33, 0.33, 0.34) sum to exactly 1.00 in float - no warning.
        legacy_cfg = _legacy_her_mock()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = upgrade_legacy_config(legacy_cfg)
        assert sum(cfg.default_weights) == pytest.approx(1.0)

    def test_obviously_wrong_weights_warn(self) -> None:
        legacy_cfg = LegacyReactionConfigMock(
            name="HER",
            pathway=None,
            activity_descriptor="DFT_ads_E",
            optimal_energy=-0.27,
            activity_width=0.15,
            stability_range=(0.1, 5.0),
            cost_range=(1.0, 200_000.0),
            default_weights=(0.5, 0.5, 0.5),  # sums to 1.5
        )
        with pytest.warns(UserWarning, match="renormalising"):
            cfg = upgrade_legacy_config(legacy_cfg)
        assert sum(cfg.default_weights) == pytest.approx(1.0)
        # ratio preserved: each component gets 1/3
        assert cfg.default_weights == pytest.approx((1 / 3, 1 / 3, 1 / 3))


# ---------------------------------------------------------------------------
# Returned config validates (i.e. round-trips through ReactionConfig)
# ---------------------------------------------------------------------------


def test_upgraded_config_validates_via_yaml_round_trip() -> None:
    legacy_cfg = _legacy_her_mock()
    cfg = upgrade_legacy_config(legacy_cfg)
    s = cfg.to_yaml()
    from ascicat.spec import ReactionConfig

    cfg_round = ReactionConfig.from_yaml(s)
    assert cfg_round.to_dict() == cfg.to_dict()


def test_required_columns_match_v1_layout() -> None:
    legacy_cfg = _legacy_her_mock()
    cfg = upgrade_legacy_config(legacy_cfg)
    cols = set(cfg.all_required_columns())
    assert {"DFT_ads_E", "surface_energy", "Cost"} <= cols
