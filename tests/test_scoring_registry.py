"""Unit tests for ``ascicat.scoring_registry``.

Each scorer is checked against analytically known values: apex, half-width,
clipping behaviour, NaN propagation, parameter validation. Shared invariants
(output in [0, 1], NaN propagates) are checked across all scorers via
parametrize.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ascicat.scoring_registry import ScoringRegistry

# ---------------------------------------------------------------------------
# Registry mechanics
# ---------------------------------------------------------------------------

EXPECTED_NAMES = frozenset(
    {
        "volcano_linear",
        "volcano_gaussian",
        "volcano_log",
        "lower_is_better_linear",
        "lower_is_better_log",
        "higher_is_better_linear",
        "higher_is_better_log",
        "pourbaix_step",
        "sigmoid",
        "binned",
        "binary_guard",
        "inverse_linear",
    }
)


def test_registry_lists_all_twelve_scorers() -> None:
    assert frozenset(ScoringRegistry.names()) == EXPECTED_NAMES
    assert len(ScoringRegistry.names()) == 12


def test_registry_get_unknown_raises() -> None:
    with pytest.raises(KeyError, match="unknown scorer"):
        ScoringRegistry.get("nonsense")


def test_registry_contains() -> None:
    assert "volcano_linear" in ScoringRegistry
    assert "nonsense" not in ScoringRegistry


def test_registry_double_registration_raises() -> None:
    with pytest.raises(ValueError, match="already registered"):

        @ScoringRegistry.register("volcano_linear")
        def _bad(values, params):  # type: ignore[no-untyped-def]
            return values


# ---------------------------------------------------------------------------
# volcano_linear
# ---------------------------------------------------------------------------


class TestVolcanoLinear:
    fn = staticmethod(ScoringRegistry.get("volcano_linear"))

    def test_apex_is_one(self) -> None:
        s = self.fn(np.array([0.0]), {"x_star": 0.0, "sigma": 0.15})
        assert s[0] == pytest.approx(1.0)

    def test_at_one_sigma_is_zero(self) -> None:
        s = self.fn(np.array([0.15, -0.15]), {"x_star": 0.0, "sigma": 0.15})
        assert s == pytest.approx([0.0, 0.0])

    def test_far_outside_clipped(self) -> None:
        s = self.fn(np.array([5.0, -5.0]), {"x_star": 0.0, "sigma": 0.15})
        assert (s == 0.0).all()

    def test_half_width_is_half(self) -> None:
        s = self.fn(np.array([0.075]), {"x_star": 0.0, "sigma": 0.15})
        assert s[0] == pytest.approx(0.5)

    def test_invalid_sigma_zero(self) -> None:
        with pytest.raises(ValueError, match="sigma must be > 0"):
            self.fn(np.array([0.0]), {"x_star": 0.0, "sigma": 0.0})

    def test_invalid_sigma_negative(self) -> None:
        with pytest.raises(ValueError):
            self.fn(np.array([0.0]), {"x_star": 0.0, "sigma": -1.0})

    def test_missing_param_raises(self) -> None:
        with pytest.raises(KeyError):
            self.fn(np.array([0.0]), {"x_star": 0.0})


# ---------------------------------------------------------------------------
# volcano_gaussian
# ---------------------------------------------------------------------------


class TestVolcanoGaussian:
    fn = staticmethod(ScoringRegistry.get("volcano_gaussian"))

    def test_apex_is_one(self) -> None:
        s = self.fn(np.array([0.0]), {"x_star": 0.0, "sigma": 0.15})
        assert s[0] == pytest.approx(1.0)

    def test_at_one_sigma_equals_exp_minus_half(self) -> None:
        s = self.fn(np.array([0.15]), {"x_star": 0.0, "sigma": 0.15})
        assert s[0] == pytest.approx(math.exp(-0.5))

    def test_at_two_sigma_equals_exp_minus_two(self) -> None:
        s = self.fn(np.array([0.30]), {"x_star": 0.0, "sigma": 0.15})
        assert s[0] == pytest.approx(math.exp(-2.0))

    def test_symmetric_around_apex(self) -> None:
        s = self.fn(np.array([-0.30, 0.30]), {"x_star": 0.0, "sigma": 0.15})
        assert s[0] == pytest.approx(s[1])

    def test_invalid_sigma(self) -> None:
        with pytest.raises(ValueError):
            self.fn(np.array([0.0]), {"x_star": 0.0, "sigma": 0.0})


# ---------------------------------------------------------------------------
# volcano_log
# ---------------------------------------------------------------------------


class TestVolcanoLog:
    fn = staticmethod(ScoringRegistry.get("volcano_log"))

    def test_apex_at_x_star(self) -> None:
        # apex at i₀ = 1e-3 A/cm² (Pt-like)
        s = self.fn(np.array([1e-3]), {"x_star": 1e-3, "sigma": 1.0})
        assert s[0] == pytest.approx(1.0)

    def test_one_decade_off_gaussian(self) -> None:
        s = self.fn(np.array([1e-2]), {"x_star": 1e-3, "sigma": 1.0})
        assert s[0] == pytest.approx(math.exp(-0.5))

    def test_negative_input_is_nan(self) -> None:
        s = self.fn(np.array([-1.0, 1e-3]), {"x_star": 1e-3, "sigma": 1.0})
        assert np.isnan(s[0])
        assert s[1] == pytest.approx(1.0)

    def test_zero_input_is_nan(self) -> None:
        s = self.fn(np.array([0.0]), {"x_star": 1e-3, "sigma": 1.0})
        assert np.isnan(s[0])

    def test_linear_shape(self) -> None:
        s = self.fn(
            np.array([1e-3, 1e-2]), {"x_star": 1e-3, "sigma": 1.0, "shape": "linear"}
        )
        assert s[0] == pytest.approx(1.0)
        assert s[1] == pytest.approx(0.0)

    def test_invalid_x_star(self) -> None:
        with pytest.raises(ValueError, match="x_star must be > 0"):
            self.fn(np.array([1.0]), {"x_star": 0.0, "sigma": 1.0})

    def test_invalid_shape(self) -> None:
        with pytest.raises(ValueError, match="shape must be"):
            self.fn(
                np.array([1.0]), {"x_star": 1.0, "sigma": 1.0, "shape": "wibble"}
            )


# ---------------------------------------------------------------------------
# lower_is_better_linear
# ---------------------------------------------------------------------------


class TestLowerIsBetterLinear:
    fn = staticmethod(ScoringRegistry.get("lower_is_better_linear"))

    def test_endpoints_and_midpoint(self) -> None:
        s = self.fn(np.array([0.0, 0.5, 1.0]), {"x_min": 0.0, "x_max": 1.0})
        assert s == pytest.approx([1.0, 0.5, 0.0])

    def test_clipping(self) -> None:
        s = self.fn(np.array([-0.5, 1.5]), {"x_min": 0.0, "x_max": 1.0})
        assert s == pytest.approx([1.0, 0.0])

    def test_invalid_range(self) -> None:
        with pytest.raises(ValueError):
            self.fn(np.array([0.0]), {"x_min": 1.0, "x_max": 0.0})


# ---------------------------------------------------------------------------
# lower_is_better_log
# ---------------------------------------------------------------------------


class TestLowerIsBetterLog:
    fn = staticmethod(ScoringRegistry.get("lower_is_better_log"))

    def test_endpoints(self) -> None:
        s = self.fn(np.array([1.0, 1e5]), {"x_min": 1.0, "x_max": 1e5})
        assert s == pytest.approx([1.0, 0.0])

    def test_log_midpoint(self) -> None:
        # log10 midpoint of [0, 5] is 2.5 → 10**2.5 ≈ 316.23
        s = self.fn(np.array([10**2.5]), {"x_min": 1.0, "x_max": 1e5})
        assert s[0] == pytest.approx(0.5)

    def test_zero_input_is_nan(self) -> None:
        s = self.fn(np.array([0.0, 1.0]), {"x_min": 1.0, "x_max": 1e5})
        assert np.isnan(s[0])
        assert s[1] == pytest.approx(1.0)

    def test_invalid_xmin_zero(self) -> None:
        with pytest.raises(ValueError):
            self.fn(np.array([1.0]), {"x_min": 0.0, "x_max": 1e5})

    def test_invalid_xmin_negative(self) -> None:
        with pytest.raises(ValueError):
            self.fn(np.array([1.0]), {"x_min": -1.0, "x_max": 1e5})

    def test_v1_cost_use_case(self) -> None:
        # Pt at $32k/kg vs Fe at $0.5/kg vs midpoint
        s = self.fn(
            np.array([32_000.0, 0.5, np.sqrt(32_000.0 * 0.5)]),
            {"x_min": 0.5, "x_max": 32_000.0},
        )
        assert s[0] == pytest.approx(0.0)
        assert s[1] == pytest.approx(1.0)
        assert s[2] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# higher_is_better_linear / higher_is_better_log
# ---------------------------------------------------------------------------


class TestHigherIsBetterLinear:
    fn = staticmethod(ScoringRegistry.get("higher_is_better_linear"))

    def test_endpoints_and_midpoint(self) -> None:
        s = self.fn(np.array([0.0, 0.5, 1.0]), {"x_min": 0.0, "x_max": 1.0})
        assert s == pytest.approx([0.0, 0.5, 1.0])

    def test_clipping(self) -> None:
        s = self.fn(np.array([-0.5, 1.5]), {"x_min": 0.0, "x_max": 1.0})
        assert s == pytest.approx([0.0, 1.0])


class TestHigherIsBetterLog:
    fn = staticmethod(ScoringRegistry.get("higher_is_better_log"))

    def test_endpoints(self) -> None:
        s = self.fn(np.array([1.0, 1e6]), {"x_min": 1.0, "x_max": 1e6})
        assert s == pytest.approx([0.0, 1.0])

    def test_s_number_use_case(self) -> None:
        # IrO2 (S~10^6) vs RuO2 (S~10^4) - expected from Cherevko 2018
        s = self.fn(np.array([1e6, 1e4]), {"x_min": 1e3, "x_max": 1e7})
        # log range = 4 decades; IrO2 at 3 decades above x_min → 0.75
        assert s[0] == pytest.approx(0.75)
        assert s[1] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# pourbaix_step
# ---------------------------------------------------------------------------


class TestPourbaixStep:
    fn = staticmethod(ScoringRegistry.get("pourbaix_step"))

    def test_below_zero_is_one(self) -> None:
        s = self.fn(np.array([-0.5, -0.001, 0.0]), {"tau": 0.05})
        assert s == pytest.approx([1.0, 1.0, 1.0])

    def test_at_tau_is_exp_minus_one(self) -> None:
        s = self.fn(np.array([0.05]), {"tau": 0.05})
        assert s[0] == pytest.approx(math.exp(-1.0))

    def test_at_two_tau(self) -> None:
        s = self.fn(np.array([0.10]), {"tau": 0.05})
        assert s[0] == pytest.approx(math.exp(-2.0))

    def test_far_above_zero_decays_to_zero(self) -> None:
        s = self.fn(np.array([1.0]), {"tau": 0.05})
        assert s[0] < 1e-8

    def test_invalid_tau(self) -> None:
        with pytest.raises(ValueError, match="tau must be > 0"):
            self.fn(np.array([0.0]), {"tau": 0.0})


# ---------------------------------------------------------------------------
# sigmoid
# ---------------------------------------------------------------------------


class TestSigmoid:
    fn = staticmethod(ScoringRegistry.get("sigmoid"))

    def test_lower_better_at_x0_is_half(self) -> None:
        s = self.fn(np.array([0.5]), {"x0": 0.5, "k": 0.1})
        assert s[0] == pytest.approx(0.5)

    def test_lower_better_below_x0_high(self) -> None:
        s = self.fn(np.array([0.0]), {"x0": 0.5, "k": 0.05})
        assert s[0] > 0.99

    def test_lower_better_above_x0_low(self) -> None:
        s = self.fn(np.array([1.0]), {"x0": 0.5, "k": 0.05})
        assert s[0] < 0.01

    def test_higher_better_inverts(self) -> None:
        s = self.fn(
            np.array([0.0, 1.0]),
            {"x0": 0.5, "k": 0.05, "direction": "higher_better"},
        )
        assert s[0] < 0.01
        assert s[1] > 0.99

    def test_extreme_inputs_no_overflow(self) -> None:
        # Without scipy.special.expit this would warn-and-error under our
        # filterwarnings = "error" config.
        s = self.fn(np.array([1e6, -1e6]), {"x0": 0.0, "k": 1.0})
        assert np.all(np.isfinite(s))
        assert s[0] < 1e-10
        assert s[1] > 1.0 - 1e-10

    def test_invalid_direction(self) -> None:
        with pytest.raises(ValueError, match="direction must be"):
            self.fn(np.array([0.0]), {"x0": 0.0, "k": 1.0, "direction": "wibble"})

    def test_invalid_k(self) -> None:
        with pytest.raises(ValueError):
            self.fn(np.array([0.0]), {"x0": 0.0, "k": 0.0})


# ---------------------------------------------------------------------------
# binned
# ---------------------------------------------------------------------------


class TestBinned:
    fn = staticmethod(ScoringRegistry.get("binned"))

    def test_hhi_tier_lookup(self) -> None:
        # USGS HHI tiers: <1500 unconcentrated, 1500-2500 moderate, >=2500 high
        bins = [(1500, 1.0), (2500, 0.5)]
        s = self.fn(
            np.array([1000, 1500, 2000, 2500, 3000]),
            {"bins": bins, "default": 0.0},
        )
        # Boundaries: x=1500 falls in first bin (≤1500); x=2500 falls in second
        assert s == pytest.approx([1.0, 1.0, 0.5, 0.5, 0.0])

    def test_default_score(self) -> None:
        s = self.fn(np.array([5.0]), {"bins": [(1.0, 1.0)], "default": 0.3})
        assert s[0] == pytest.approx(0.3)

    def test_unsorted_bins_raises(self) -> None:
        with pytest.raises(ValueError, match="strictly increasing"):
            self.fn(np.array([1.0]), {"bins": [(2.0, 1.0), (1.0, 0.5)]})

    def test_empty_bins_raises(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            self.fn(np.array([1.0]), {"bins": []})

    def test_nan_propagates(self) -> None:
        s = self.fn(np.array([np.nan, 1000.0]), {"bins": [(1500.0, 1.0)]})
        assert np.isnan(s[0])
        assert s[1] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# binary_guard
# ---------------------------------------------------------------------------


class TestBinaryGuard:
    fn = staticmethod(ScoringRegistry.get("binary_guard"))

    def test_pourbaix_hard_cut(self) -> None:
        # ΔG_pbx ≤ 0 ⇒ stable (passes); > 0 ⇒ fails
        s = self.fn(
            np.array([-0.5, 0.0, 0.1]),
            {"predicate": "<=", "threshold": 0.0},
        )
        assert s == pytest.approx([1.0, 1.0, 0.0])

    def test_critical_mineral_flag(self) -> None:
        s = self.fn(
            np.array([0, 1]),
            {
                "predicate": "==",
                "threshold": 1,
                "passes_score": 0.3,
                "fails_score": 1.0,
            },
        )
        # is_critical == 1 ⇒ "passes the predicate" with passes_score 0.3
        assert s == pytest.approx([1.0, 0.3])

    def test_unknown_predicate(self) -> None:
        with pytest.raises(ValueError, match="predicate must be"):
            self.fn(np.array([0.0]), {"predicate": "~~", "threshold": 0.0})

    def test_score_out_of_range(self) -> None:
        with pytest.raises(ValueError):
            self.fn(
                np.array([0.0]),
                {"predicate": "<=", "threshold": 0.0, "passes_score": 1.5},
            )

    def test_nan_propagates(self) -> None:
        s = self.fn(
            np.array([np.nan, 0.0, 0.1]),
            {"predicate": "<=", "threshold": 0.0},
        )
        assert np.isnan(s[0])
        assert s[1] == pytest.approx(1.0)
        assert s[2] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# inverse_linear (legacy alias)
# ---------------------------------------------------------------------------


class TestInverseLinear:
    fn = staticmethod(ScoringRegistry.get("inverse_linear"))

    def test_v1_surface_energy(self) -> None:
        # γ_min = 0.5, γ_max = 2.5 (J/m²) - typical metal range
        s = self.fn(np.array([0.5, 1.5, 2.5]), {"x_min": 0.5, "x_max": 2.5})
        assert s == pytest.approx([1.0, 0.5, 0.0])

    def test_clips_below_x_min(self) -> None:
        s = self.fn(np.array([0.1]), {"x_min": 0.5, "x_max": 2.5})
        assert s[0] == pytest.approx(1.0)

    def test_clips_above_x_max(self) -> None:
        s = self.fn(np.array([5.0]), {"x_min": 0.5, "x_max": 2.5})
        assert s[0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Cross-scorer invariants
# ---------------------------------------------------------------------------

ALL_SCORER_PARAMS = [
    ("volcano_linear", {"x_star": 0.0, "sigma": 0.15}),
    ("volcano_gaussian", {"x_star": 0.0, "sigma": 0.15}),
    ("volcano_log", {"x_star": 1.0, "sigma": 1.0}),
    ("lower_is_better_linear", {"x_min": 0.0, "x_max": 1.0}),
    ("lower_is_better_log", {"x_min": 1.0, "x_max": 100.0}),
    ("higher_is_better_linear", {"x_min": 0.0, "x_max": 1.0}),
    ("higher_is_better_log", {"x_min": 1.0, "x_max": 100.0}),
    ("pourbaix_step", {"tau": 0.05}),
    ("sigmoid", {"x0": 0.5, "k": 0.1}),
    ("binned", {"bins": [(0.5, 1.0), (1.0, 0.5)]}),
    ("binary_guard", {"predicate": "<=", "threshold": 0.5}),
    ("inverse_linear", {"x_min": 0.5, "x_max": 2.5}),
]


@pytest.mark.parametrize("name,params", ALL_SCORER_PARAMS)
def test_all_scorers_return_in_unit_interval(name: str, params: dict) -> None:
    fn = ScoringRegistry.get(name)
    x = np.array([-2.0, -1.0, -0.1, 0.0, 0.1, 1.0, 2.0])
    s = fn(x, params)
    assert s.shape == x.shape
    assert s.dtype == np.float64
    finite = s[np.isfinite(s)]
    assert ((finite >= 0.0) & (finite <= 1.0)).all(), f"{name}: out-of-range scores"


@pytest.mark.parametrize("name,params", ALL_SCORER_PARAMS)
def test_nan_propagates(name: str, params: dict) -> None:
    fn = ScoringRegistry.get(name)
    s = fn(np.array([np.nan, 1.0]), params)
    assert np.isnan(s[0]), f"{name}: NaN input did not propagate to NaN output"


@pytest.mark.parametrize("name,params", ALL_SCORER_PARAMS)
def test_all_scorers_accept_pandas_series(name: str, params: dict) -> None:
    import pandas as pd

    fn = ScoringRegistry.get(name)
    s = fn(pd.Series([0.0, 1.0, 2.0]), params)
    assert isinstance(s, np.ndarray)
    assert s.shape == (3,)


@pytest.mark.parametrize("name,params", ALL_SCORER_PARAMS)
def test_all_scorers_reject_2d_input(name: str, params: dict) -> None:
    fn = ScoringRegistry.get(name)
    with pytest.raises(ValueError, match="1-D"):
        fn(np.array([[1.0, 2.0], [3.0, 4.0]]), params)
