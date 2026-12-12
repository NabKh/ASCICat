"""DFT reference and free-energy corrections applied before scoring.

ASCICat scores the descriptor values it is given; if those carry the well-known
DFT reference errors, the ranking inherits them. Uncorrected gas-phase
references - O2 in particular - shift the apex of a reaction volcano and can
reverse the relative order of candidates. This module collects the standard,
convention-level corrections as opt-in helpers the caller applies upstream of
scoring - so they are used once, consistently, and traceably rather than
re-derived per project. They are not invoked automatically by the scoring
pipeline; the descriptor values handed to ASCICat are scored as given.

Nothing here is fitted or guessed. The potential term is the exact
computational-hydrogen-electrode (CHE) shift, the free-energy assembly is the
definitional G = E + ZPE - T*S, and the oxygen reference uses the experimental
formation free energy of water to bypass the poorly described O2 molecule. The
functional- and species-specific vibrational (ZPE) and entropic (T*S) terms are
supplied by the caller, because their correct values depend on the calculation
and ASCICat will not invent them.

References
----------
- N{\\o}rskov, J. K. et al. J. Phys. Chem. B 108, 17886 (2004).
  DOI: 10.1021/jp047349j. (Computational hydrogen electrode; water reference.)
"""

from __future__ import annotations

import numpy as np

#: Experimental Gibbs free energy of formation of liquid water at 298.15 K,
#: H2(g) + 1/2 O2(g) -> H2O(l), in eV (-237.14 kJ/mol / 96.485 kJ/mol per eV
#: = -2.4578 eV).
DG_FORMATION_H2O_LIQUID_EV = -2.4578
#: Same for gas-phase water, -228.61 kJ/mol.
DG_FORMATION_H2O_GAS_EV = -2.3694


def che_free_energy(
    delta_e,
    *,
    zpe=0.0,
    ts=0.0,
    n_electrons: int = 0,
    potential_V: float = 0.0,
):
    """Assemble a reaction / adsorption free energy under the CHE.

    .. math:: \\Delta G = \\Delta E + \\Delta\\mathrm{ZPE} - T\\Delta S
                          - n\\,e\\,U

    Parameters
    ----------
    delta_e : float or array-like
        Electronic (DFT) energy change, eV.
    zpe, ts : float or array-like, optional
        Zero-point-energy change and entropic term :math:`T\\Delta S` at the
        operating temperature, eV. Supply the values appropriate to your
        functional and intermediates; both default to 0.
    n_electrons : int, optional
        Signed number of coupled proton-electron transfers, counted as
        electrons *released* by the step as written: positive for a step
        written as an oxidation (for example OER steps, ``n = +1``) and
        negative for a step written as a reduction (HER, ORR, CO2RR or NRR
        steps, ``n = -1``), so that ``-n e U`` has the right sign.
    potential_V : float, optional
        Electrode potential on the RHE scale, V. The pH dependence cancels on
        the RHE scale, so it does not enter here.

    Returns
    -------
    float or numpy.ndarray
        The corrected free energy, scalar in, scalar out.
    """
    g = (
        np.asarray(delta_e, dtype=float)
        + np.asarray(zpe, dtype=float)
        - np.asarray(ts, dtype=float)
        - float(n_electrons) * float(potential_V)
    )
    return g.item() if g.ndim == 0 else g


def oxygen_chemical_potential_from_water(
    g_h2o,
    g_h2,
    *,
    dg_formation_h2o: float = DG_FORMATION_H2O_LIQUID_EV,
):
    """Oxygen chemical potential referenced to water, bypassing gas-phase O2.

    .. math:: \\mu_\\mathrm{O} = G[\\mathrm{H_2O}] - G[\\mathrm{H_2}]
                                 - \\Delta G_f(\\mathrm{H_2O})

    Using H2O and H2 - both well described by GGA - together with the
    experimental water formation free energy avoids the GGA overbinding of O2
    (~0.4 eV) that would otherwise propagate into every O-containing
    intermediate. Pass :data:`DG_FORMATION_H2O_GAS_EV` for a gas-phase
    reference.

    Parameters
    ----------
    g_h2o, g_h2 : float or array-like
        DFT free energies of water and hydrogen, eV. With the default
        liquid-water formation energy, ``g_h2o`` must be the free energy of
        liquid water (in practice gas-phase water at its vapour pressure,
        about 0.035 bar at 298 K); using a 1 bar gas-phase water instead
        introduces an error of about 0.09 eV.
    dg_formation_h2o : float, optional
        Experimental water formation free energy, eV. Default liquid water,
        -237.14 kJ/mol = -2.4578 eV.

    Returns
    -------
    float or numpy.ndarray
    """
    mu = (
        np.asarray(g_h2o, dtype=float)
        - np.asarray(g_h2, dtype=float)
        - float(dg_formation_h2o)
    )
    return mu.item() if mu.ndim == 0 else mu
