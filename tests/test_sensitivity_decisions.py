"""Selection-probability and uncertainty-sampling rules of the bootstraps."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ascicat.calculator import ASCICalculator
from ascicat.reactions import get_default_config
from ascicat.reactions._common import cost_descriptor
from ascicat.sensitivity import SensitivityAnalyzer


def _df(**overrides: list) -> pd.DataFrame:
    base = {
        "name": ["Pt", "Pd", "Ni", "MoS2_edge", "Au", "Cu"],
        "dG_H": [-0.09, -0.18, -0.28, 0.06, 0.30, 0.10],
        "dG_H_sigma": [0.05, 0.06, 0.07, 0.10, 0.08, 0.06],
        "surface_energy": [2.49, 2.00, 2.45, 0.50, 1.51, 1.79],
        "cost_USD_per_kg": [32_000.0, 50_000.0, 18.0, 200.0, 75_000.0, 9.0],
        "HHI": [6800, 6800, 1500, 4500, 1200, 1500],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_nan_scored_rows_never_count_as_top_k() -> None:
    df = _df(dG_H=[-0.09, np.nan, -0.28, np.nan, 0.30, 0.10])
    sa = SensitivityAnalyzer(ASCICalculator(get_default_config("HER")), df)
    res = sa.weight_bootstrap(n_samples=100, seed=1, top_k=(4, 5, 6))
    nan_rows = [1, 3]
    for k in (4, 5, 6):
        assert (res.loc[nan_rows, f"prob_top{k}"] == 0.0).all()
    assert (res.loc[nan_rows, "frac_nan"] == 1.0).all()


def test_top_k_probabilities_sum_to_at_most_k_with_ties() -> None:
    # two identical candidates tie exactly in every draw
    df = _df()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    sa = SensitivityAnalyzer(ASCICalculator(get_default_config("HER")), df)
    res = sa.weight_bootstrap(n_samples=400, seed=2, top_k=(1, 2, 3))
    for k in (1, 2, 3):
        assert res[f"prob_top{k}"].sum() <= k + 1e-12


def test_missing_sigma_with_defined_value_raises() -> None:
    df = _df(dG_H_sigma=[0.05, np.nan, 0.07, 0.10, 0.08, 0.06])
    sa = SensitivityAnalyzer(ASCICalculator(get_default_config("HER")), df)
    with pytest.raises(ValueError, match="missing"):
        sa.descriptor_uncertainty_bootstrap(n_samples=10, seed=3)


def test_log_scored_descriptor_stays_positive() -> None:
    cfg = get_default_config("HER")
    cost = cost_descriptor(uncertainty_column="cost_sigma")
    pillar = cfg.pillars["cost"]
    new_cost = pillar.__class__(
        name=pillar.name,
        descriptors=(cost,) + tuple(pillar.descriptors[1:]),
        aggregator=pillar.aggregator,
        aggregator_weights=pillar.aggregator_weights,
        guards=pillar.guards,
    )
    cfg = cfg.with_pillar("cost", new_cost)
    # a cheap candidate with a price uncertainty as large as its price
    df = _df(cost_USD_per_kg=[32_000.0, 50_000.0, 18.0, 200.0, 75_000.0, 1.0])
    df["cost_sigma"] = [100.0, 100.0, 5.0, 20.0, 100.0, 1.0]
    sa = SensitivityAnalyzer(ASCICalculator(cfg), df)
    res = sa.descriptor_uncertainty_bootstrap(n_samples=300, seed=4, top_k=(1,))
    # Gaussian noise would push about 16 % of the draws below zero (NaN score);
    # log-normal sampling keeps every draw defined
    assert (res["frac_nan"] == 0.0).all()


def test_scoring_range_reports_fallbacks() -> None:
    sa = SensitivityAnalyzer(ASCICalculator(get_default_config("HER")), _df())
    res = sa.scoring_range_bootstrap(n_samples=20, seed=5)
    assert "n_fallback" in res.attrs
    assert res.attrs["n_fallback"] == 0
