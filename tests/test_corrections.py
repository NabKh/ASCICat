"""Tests for ``ascicat.corrections``."""

from __future__ import annotations

import numpy as np
import pytest

from ascicat.corrections import (
    DG_FORMATION_H2O_GAS_EV,
    DG_FORMATION_H2O_LIQUID_EV,
    che_free_energy,
    oxygen_chemical_potential_from_water,
)


class TestCheFreeEnergy:
    def test_plain_assembly(self) -> None:
        # G = E + ZPE - TS
        assert che_free_energy(-0.50, zpe=0.04, ts=0.20) == pytest.approx(-0.66)

    def test_potential_term(self) -> None:
        # two proton-electron transfers shifted by U = 0.5 V -> -1.0 eV
        assert che_free_energy(0.0, n_electrons=2, potential_V=0.5) == pytest.approx(-1.0)

    def test_scalar_in_scalar_out(self) -> None:
        assert isinstance(che_free_energy(0.1), float)

    def test_vectorised(self) -> None:
        out = che_free_energy(np.array([0.0, -0.5]), zpe=0.04)
        assert isinstance(out, np.ndarray)
        np.testing.assert_allclose(out, [0.04, -0.46])


class TestOxygenReference:
    def test_identity(self) -> None:
        # mu_O = G[H2O] - G[H2] - dGf
        mu = oxygen_chemical_potential_from_water(
            g_h2o=-14.0, g_h2=-6.0, dg_formation_h2o=-2.4583
        )
        assert mu == pytest.approx(-14.0 + 6.0 + 2.4583)

    def test_default_uses_liquid_water(self) -> None:
        mu_default = oxygen_chemical_potential_from_water(-14.0, -6.0)
        mu_liquid = oxygen_chemical_potential_from_water(
            -14.0, -6.0, dg_formation_h2o=DG_FORMATION_H2O_LIQUID_EV
        )
        assert mu_default == pytest.approx(mu_liquid)

    def test_gas_and_liquid_differ(self) -> None:
        mu_gas = oxygen_chemical_potential_from_water(
            -14.0, -6.0, dg_formation_h2o=DG_FORMATION_H2O_GAS_EV
        )
        mu_liquid = oxygen_chemical_potential_from_water(-14.0, -6.0)
        assert mu_gas != pytest.approx(mu_liquid)

    def test_constants_have_expected_sign_and_magnitude(self) -> None:
        # Both formation energies are exothermic and near -2.4 eV.
        assert -2.6 < DG_FORMATION_H2O_LIQUID_EV < -2.3
        assert -2.6 < DG_FORMATION_H2O_GAS_EV < -2.3
        assert DG_FORMATION_H2O_LIQUID_EV < DG_FORMATION_H2O_GAS_EV
