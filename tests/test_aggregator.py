"""Unit tests for ``ascicat.aggregator`` - analytical truth values."""

from __future__ import annotations

import numpy as np
import pytest

from ascicat.aggregator import PillarAggregator

EXPECTED_NAMES = frozenset(
    {"weighted_sum", "geometric_mean", "min_worst", "tchebycheff"}
)


# ---------------------------------------------------------------------------
# Registry mechanics
# ---------------------------------------------------------------------------


def test_registry_lists_all_four() -> None:
    assert frozenset(PillarAggregator.names()) == EXPECTED_NAMES


def test_registry_get_unknown_raises() -> None:
    with pytest.raises(KeyError, match="unknown aggregator"):
        PillarAggregator.get("nonsense")


def test_registry_contains() -> None:
    assert "weighted_sum" in PillarAggregator
    assert "nonsense" not in PillarAggregator


def test_double_registration_raises() -> None:
    with pytest.raises(ValueError, match="already registered"):

        @PillarAggregator.register("weighted_sum")
        def _bad(scores, weights):  # type: ignore[no-untyped-def]
            return scores


# ---------------------------------------------------------------------------
# Shared validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(EXPECTED_NAMES))
class TestValidation:
    def test_weights_must_sum_to_one(self, name: str) -> None:
        fn = PillarAggregator.get(name)
        with pytest.raises(ValueError, match="sum to 1"):
            fn(np.array([[0.5, 0.5]]), np.array([0.3, 0.3]))

    def test_negative_weights_rejected(self, name: str) -> None:
        fn = PillarAggregator.get(name)
        with pytest.raises(ValueError, match="≥ 0"):
            fn(np.array([[0.5, 0.5]]), np.array([1.5, -0.5]))

    def test_shape_mismatch_rejected(self, name: str) -> None:
        fn = PillarAggregator.get(name)
        with pytest.raises(ValueError, match="descriptor column"):
            fn(np.array([[0.5, 0.5]]), np.array([0.5, 0.3, 0.2]))

    def test_three_d_input_rejected(self, name: str) -> None:
        fn = PillarAggregator.get(name)
        with pytest.raises(ValueError, match="1-D or 2-D"):
            fn(np.zeros((2, 2, 2)), np.array([1.0]))

    def test_one_d_scores_treated_as_single_descriptor(self, name: str) -> None:
        fn = PillarAggregator.get(name)
        out = fn(np.array([0.2, 0.8]), np.array([1.0]))
        assert out.shape == (2,)
        assert out == pytest.approx([0.2, 0.8])

    def test_empty_weights_rejected(self, name: str) -> None:
        fn = PillarAggregator.get(name)
        with pytest.raises(ValueError):
            fn(np.zeros((3, 0)), np.array([]))


# ---------------------------------------------------------------------------
# weighted_sum
# ---------------------------------------------------------------------------


class TestWeightedSum:
    fn = staticmethod(PillarAggregator.get("weighted_sum"))

    def test_two_descriptors(self) -> None:
        scores = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
        weights = np.array([0.7, 0.3])
        out = self.fn(scores, weights)
        # 0.7*1 + 0.3*0 = 0.7;  0.7*0.5 + 0.3*0.5 = 0.5;  0.7*0 + 0.3*1 = 0.3
        assert out == pytest.approx([0.7, 0.5, 0.3])

    def test_equal_weights_is_arithmetic_mean(self) -> None:
        scores = np.array([[0.4, 0.6, 0.8]])
        weights = np.array([1 / 3, 1 / 3, 1 / 3])
        out = self.fn(scores, weights)
        assert out[0] == pytest.approx(0.6)

    def test_one_descriptor_passthrough(self) -> None:
        out = self.fn(np.array([[0.42], [0.13]]), np.array([1.0]))
        assert out == pytest.approx([0.42, 0.13])

    def test_nan_propagates_when_weighted(self) -> None:
        out = self.fn(np.array([[np.nan, 0.5]]), np.array([0.5, 0.5]))
        assert np.isnan(out[0])

    def test_nan_in_zero_weight_is_exempt(self) -> None:
        # Per the module contract, a zero-weight descriptor is OFF: its NaN
        # (or any) value must not contaminate the result. Here desc-2 carries
        # all the weight, so the score is just its value.
        out = self.fn(np.array([[np.nan, 0.5]]), np.array([0.0, 1.0]))
        assert out[0] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# geometric_mean
# ---------------------------------------------------------------------------


class TestGeometricMean:
    fn = staticmethod(PillarAggregator.get("geometric_mean"))

    def test_equal_weights_is_pure_geomean(self) -> None:
        # geomean of [0.25, 1.0] with w=[0.5, 0.5] is sqrt(0.25*1.0) = 0.5
        out = self.fn(np.array([[0.25, 1.0]]), np.array([0.5, 0.5]))
        assert out[0] == pytest.approx(0.5)

    def test_zero_in_any_leg_yields_zero(self) -> None:
        out = self.fn(np.array([[0.0, 1.0]]), np.array([0.5, 0.5]))
        assert out[0] == pytest.approx(0.0)

    def test_unequal_weights(self) -> None:
        # w=[0.9, 0.1]: result ≈ 0.25^0.9 * 1.0^0.1 = 0.25^0.9
        out = self.fn(np.array([[0.25, 1.0]]), np.array([0.9, 0.1]))
        expected = 0.25**0.9
        assert out[0] == pytest.approx(expected)

    def test_zero_weight_skipped_so_zero_score_does_not_kill(self) -> None:
        # if w_2 = 0, descriptor 2 is unused; result depends only on desc 1
        out = self.fn(np.array([[0.7, 0.0]]), np.array([1.0, 0.0]))
        assert out[0] == pytest.approx(0.7)

    def test_zero_weight_skipped_so_nan_does_not_kill(self) -> None:
        # NaN in zero-weight column should not contaminate
        out = self.fn(np.array([[0.7, np.nan]]), np.array([1.0, 0.0]))
        assert out[0] == pytest.approx(0.7)

    def test_nan_in_weighted_column_propagates(self) -> None:
        out = self.fn(np.array([[np.nan, 0.5]]), np.array([0.5, 0.5]))
        assert np.isnan(out[0])

    def test_one_descriptor_passthrough(self) -> None:
        out = self.fn(np.array([[0.42]]), np.array([1.0]))
        assert out[0] == pytest.approx(0.42)


# ---------------------------------------------------------------------------
# min_worst
# ---------------------------------------------------------------------------


class TestMinWorst:
    fn = staticmethod(PillarAggregator.get("min_worst"))

    def test_returns_min_across_descriptors(self) -> None:
        out = self.fn(
            np.array([[0.7, 0.3, 0.5], [0.9, 0.9, 0.9]]),
            np.array([1 / 3, 1 / 3, 1 / 3]),
        )
        assert out == pytest.approx([0.3, 0.9])

    def test_zero_weight_excluded(self) -> None:
        # if descriptor with worst score is excluded by w=0, it's ignored
        out = self.fn(
            np.array([[0.7, 0.0]]),
            np.array([1.0, 0.0]),
        )
        assert out[0] == pytest.approx(0.7)

    def test_nan_in_weighted_propagates(self) -> None:
        out = self.fn(np.array([[np.nan, 0.5]]), np.array([0.5, 0.5]))
        assert np.isnan(out[0])

    def test_one_descriptor_passthrough(self) -> None:
        out = self.fn(np.array([[0.42], [0.13]]), np.array([1.0]))
        assert out == pytest.approx([0.42, 0.13])


# ---------------------------------------------------------------------------
# tchebycheff
# ---------------------------------------------------------------------------


class TestTchebycheff:
    fn = staticmethod(PillarAggregator.get("tchebycheff"))

    def test_equal_weights_reduces_to_min(self) -> None:
        # Weights are rescaled by λ_i = w_i / max_j w_j, so equal weights give
        # λ_i = 1 and the rule collapses to 1 - max(1-s) = min(s) == min_worst.
        scores = np.array([[0.7, 0.3, 0.5]])
        w = np.array([1 / 3, 1 / 3, 1 / 3])
        out = self.fn(scores, w)
        assert out[0] == pytest.approx(0.3)  # == min(scores)

    def test_perfect_scores(self) -> None:
        out = self.fn(np.array([[1.0, 1.0, 1.0]]), np.array([0.5, 0.3, 0.2]))
        assert out[0] == pytest.approx(1.0)

    def test_one_descriptor_passthrough(self) -> None:
        out = self.fn(np.array([[0.42]]), np.array([1.0]))
        assert out[0] == pytest.approx(0.42)

    def test_unequal_weights_steers_priority(self) -> None:
        # high weight on descriptor 0 → its gap dominates.
        scores = np.array([[0.9, 0.1]])
        w = np.array([0.95, 0.05])
        out = self.fn(scores, w)
        # λ = w / max(w) = [1.0, 0.05/0.95]; gaps = [0.1*1.0, 0.9*0.0526] =
        # [0.1, 0.0474]; max = 0.1; score = 1 - 0.1 = 0.9
        assert out[0] == pytest.approx(0.9)

    def test_nan_propagates(self) -> None:
        out = self.fn(np.array([[np.nan, 0.5]]), np.array([0.5, 0.5]))
        assert np.isnan(out[0])


# ---------------------------------------------------------------------------
# Cross-aggregator invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(EXPECTED_NAMES))
def test_all_perfect_inputs_give_one(name: str) -> None:
    fn = PillarAggregator.get(name)
    out = fn(np.array([[1.0, 1.0, 1.0]]), np.array([0.5, 0.3, 0.2]))
    assert out[0] == pytest.approx(1.0)


@pytest.mark.parametrize("name", sorted(EXPECTED_NAMES))
def test_all_zero_inputs_give_zero(name: str) -> None:
    fn = PillarAggregator.get(name)
    out = fn(np.array([[0.0, 0.0, 0.0]]), np.array([0.5, 0.3, 0.2]))
    assert out[0] == pytest.approx(0.0)


def test_tchebycheff_all_zero_gives_zero() -> None:
    """With λ_i = w_i / max_j w_j the largest λ is 1, so for all-zero scores
    the dominating gap is 1 and the score is 0 - i.e. the rescaled weighted
    Tchebycheff reaches the lower floor and (with equal weights) coincides
    with min_worst, as documented."""
    fn = PillarAggregator.get("tchebycheff")
    weights = np.array([0.5, 0.3, 0.2])
    out = fn(np.zeros((1, 3)), weights)
    assert out[0] == pytest.approx(0.0)


@pytest.mark.parametrize("name", sorted(EXPECTED_NAMES))
def test_output_in_unit_interval(name: str) -> None:
    fn = PillarAggregator.get(name)
    rng = np.random.default_rng(20260506)
    scores = rng.random((50, 3))
    weights = np.array([0.5, 0.3, 0.2])
    out = fn(scores, weights)
    assert out.shape == (50,)
    finite = out[np.isfinite(out)]
    assert ((finite >= 0.0) & (finite <= 1.0)).all()


@pytest.mark.parametrize("name", sorted(EXPECTED_NAMES))
def test_one_descriptor_with_weight_one_is_identity(name: str) -> None:
    fn = PillarAggregator.get(name)
    s = np.array([[0.0], [0.25], [0.5], [0.75], [1.0]])
    out = fn(s, np.array([1.0]))
    assert out == pytest.approx(s.flatten())
