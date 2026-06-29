"""Shared pytest fixtures for the ASCICat test suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    """A deterministic random generator for reproducible tests."""
    return np.random.default_rng(seed=20260506)


@pytest.fixture
def synthetic_her_dataset() -> pd.DataFrame:
    """A small, hand-crafted HER candidate set used across integration tests.

    Columns
    -------
    name              catalyst label
    dG_H              Gibbs free energy of H adsorption (eV)
    dG_H_sigma        BEEF-vdW ensemble σ (eV) - uncertainty column
    surface_energy    γ (J/m²) - legacy stability descriptor
    dG_pbx_at_0V_pH0  bulk-Pourbaix decomposition energy at HER conditions (eV/atom)
    cost_USD_per_kg   spot price 2026 (USD/kg)
    HHI               supply-concentration index (USGS country shares)
    """
    return pd.DataFrame(
        {
            "name": ["Pt", "Pd", "Ni", "MoS2_edge", "Au", "Cu"],
            "dG_H": [-0.09, -0.18, -0.28, 0.06, 0.30, 0.10],
            "dG_H_sigma": [0.05, 0.06, 0.07, 0.10, 0.08, 0.06],
            "surface_energy": [2.49, 2.00, 2.45, 0.50, 1.51, 1.79],
            "dG_pbx_at_0V_pH0": [0.00, 0.00, 0.05, 0.00, 0.00, 0.00],
            "cost_USD_per_kg": [32_000.0, 50_000.0, 18.0, 200.0, 75_000.0, 9.0],
            "HHI": [6800, 6800, 1500, 4500, 1200, 1500],
        }
    )
