"""Shared descriptor builders used across reaction defaults.

Each reaction's ``default_config()`` composes its three pillars from these
prebuilt descriptors. Centralising the parameters (price ranges, HHI bins,
Pourbaix tau) here means a single edit propagates to all built-in
reaction configs.

Provenance of the default values. Values marked *design choice* are
ASCICat's own and are reported as such; they are not taken from the cited
literature.

- Material price: log normalisation on [x_min, x_max] USD/kg (design
  choice; the log scale reflects the six-decade spread of element prices).
  Prices themselves: USGS Mineral Commodity Summaries 2025.
- HHI tier thresholds (1500, 2500): 2010 U.S. DOJ/FTC Horizontal Merger
  Guidelines (the 2023 guidelines use different thresholds); HHI applied
  to element supply as in Gaultois et al., Chem. Mater. **25**, 2911 (2013),
  DOI: 10.1021/cm400893e. The tier scores (1.0, 0.5, 0.0) are a design choice.
- Pourbaix decomposition energy: method of Persson et al. (2012) and Singh
  et al. (2017). The exponential soft step and its τ = 0.05 eV/atom are a
  design choice, meant to absorb DFT error near ΔG_pbx = 0.
- Surface energy γ range [0.1, 5.0] J/m² (design choice) spans the values
  reported by Tran et al., Sci. Data **3**, 160080 (2016).
"""

from __future__ import annotations

from ascicat.spec import DescriptorSpec

T_K_STANDARD = 298.15
"""Standard temperature in Kelvin for ``operating_conditions['T_K']``."""

# ---------------------------------------------------------------------------
# Cost pillar building blocks
# ---------------------------------------------------------------------------


def cost_descriptor(
    column: str = "cost_USD_per_kg",
    *,
    x_min: float = 0.5,
    x_max: float = 200_000.0,
    uncertainty_column: str | None = None,
) -> DescriptorSpec:
    """Material price descriptor: log lower-is-better on $/kg.

    Default range [0.5, 200_000] $/kg covers Fe (~$0.5/kg, USGS 2025) up to
    Rh (~$150-200k/kg). Override for narrower windows (e.g. acidic OER
    candidates dominated by PGMs).

    Pass ``uncertainty_column`` (a per-candidate price σ, same $/kg units) to
    let :class:`~ascicat.sensitivity.SensitivityAnalyzer` propagate price
    volatility into the ranking via its descriptor-uncertainty bootstrap.
    """
    return DescriptorSpec(
        name=column,
        units="USD/kg",
        scoring="lower_is_better_log",
        params={"x_min": x_min, "x_max": x_max},
        direction="lower_better",
        uncertainty_column=uncertainty_column,
        description=(
            f"Material price (log normalised on [${x_min:g}, ${x_max:g}]/kg). "
            "standard single-descriptor cost convention; USGS MCS / Johnson Matthey PGM Market data."
        ),
        references=(
            "USGS Mineral Commodity Summaries 2025, doi:10.3133/mcs2025",
        ),
    )


def hhi_descriptor(column: str = "HHI") -> DescriptorSpec:
    """Herfindahl-Hirschman supply-concentration index, USGS DOJ tier bins.

    Bins: HHI ≤ 1500 (unconcentrated) → 1.0; 1500–2500 (moderate) → 0.5;
    > 2500 (high risk) → 0.0 (tiers of the 2010 DOJ/FTC guidelines; scores
    are a design choice). With the bundled shares, PGMs score 0 (Pt 5251,
    Rh 6719, Ir 7315), Cu (1013) and Au (553) score 1, and Ni (2851) scores 0.
    """
    return DescriptorSpec(
        name=column,
        units="HHI index",
        scoring="binned",
        params={"bins": [(1500.0, 1.0), (2500.0, 0.5)], "default": 0.0},
        direction="lower_better",
        description=(
            "Herfindahl-Hirschman Index of country production share "
            "(0–10 000); DOJ tiers <1500 unconcentrated, 1500–2500 moderate, "
            ">2500 high risk."
        ),
        references=(
            "U.S. DOJ and FTC, Horizontal Merger Guidelines (2010)",
            "Gaultois, M. W. et al. Chem. Mater. 25, 2911 (2013), doi:10.1021/cm400893e",
            "USGS Mineral Commodity Summaries 2025, doi:10.3133/mcs2025",
        ),
    )


def critical_mineral_guard(
    column: str = "is_us_critical_2025",
    *,
    fails_score: float = 0.7,
) -> DescriptorSpec:
    """US 2025 Critical-Minerals binary flag as a soft pillar guard.

    Convention: column value is ``0`` if the element is **not** on the US
    2025 Final List of Critical Minerals, ``1`` if it is. ``fails_score``
    is applied when the element *is* critical (the "fails" branch of the
    predicate ``== 0``); default 0.7 is a 30 % soft penalty rather than a
    hard rejection - let the user knock it down to 0.0 for strict screens.
    """
    return DescriptorSpec(
        name=column,
        units="binary",
        scoring="binary_guard",
        params={
            "predicate": "==",
            "threshold": 0,
            "passes_score": 1.0,
            "fails_score": fails_score,
        },
        direction="lower_better",
        description=(
            f"US 2025 Critical-Minerals soft guard. fails_score={fails_score:g} "
            "applied to elements on the list (Ir, Ru, Pt, Co, Ni, REEs ...)."
        ),
        references=(
            "2025 Final List of Critical Minerals, 90 FR 50494 (2025)",
            "USGS Open-File Report 2025-1047, doi:10.3133/ofr20251047",
        ),
    )


# ---------------------------------------------------------------------------
# Stability pillar building blocks
# ---------------------------------------------------------------------------


def surface_energy_descriptor(
    *, x_min: float = 0.1, x_max: float = 5.0
) -> DescriptorSpec:
    """Thermodynamic surface energy γ as inverse-linear stability proxy.

    Default range [0.1, 5.0] J/m² covers all metallic and oxide surfaces in
    typical first-principles databases (Materials Project surface-energy
    table). Lower γ scores higher. This is a proxy, not a measure of
    electrochemical stability: a low surface energy means a smaller penalty
    for exposing that facet (lower tendency to reconstruct or facet), not
    stronger bonding, and it says nothing about dissolution or oxidation
    under operating potential.

    This is legacy single-descriptor ASCICat's default stability descriptor; included for
    backward compatibility and as a fall-back when Pourbaix data are not
    available.
    """
    return DescriptorSpec(
        name="surface_energy",
        units="J/m^2",
        scoring="inverse_linear",
        params={"x_min": x_min, "x_max": x_max},
        direction="lower_better",
        description=(
            "Thermodynamic surface energy γ; vacuum-side; legacy default. "
            f"Inverse-linear on [{x_min:g}, {x_max:g}] J/m²."
        ),
        references=(
            "Tran, R. et al. Sci. Data 3, 160080 (2016)",
            "Vitos, L. et al. Surf. Sci. 411, 186 (1998)",
        ),
    )


def bulk_pourbaix_descriptor(
    *,
    U_op_V_RHE: float,
    pH_op: float,
    tau: float = 0.05,
    column: str | None = None,
) -> DescriptorSpec:
    """Soft electrochemical-stability step on bulk-Pourbaix energy.

    Expects a column ``dG_pbx_at_<U>V_pH<pH>`` (eV/atom) with the
    Materials-Project-style decomposition energy at (U_op, pH_op).
    ΔG_pbx ≤ 0 ⇒ score 1; > 0 ⇒ exponential decay with timescale τ.
    """
    if column is None:
        column = f"dG_pbx_at_{U_op_V_RHE:g}V_pH{pH_op:g}"
    return DescriptorSpec(
        name=column,
        units="eV/atom",
        scoring="pourbaix_step",
        params={"tau": tau},
        direction="lower_better",
        description=(
            f"Bulk-Pourbaix decomposition energy at U={U_op_V_RHE} V vs RHE, "
            f"pH={pH_op}; soft step τ={tau:g} eV/atom (design choice)."
        ),
        references=(
            "Persson, K. A. et al. Phys. Rev. B 85, 235438 (2012)",
            "Singh, A. K. et al. Chem. Mater. 29, 10159 (2017)",
            "Patel, A. M. et al. Phys. Chem. Chem. Phys. 21, 25323 (2019)",
        ),
    )


def s_number_descriptor(
    *, x_min: float = 1e3, x_max: float = 1e7
) -> DescriptorSpec:
    """Cherevko-Mayrhofer operando S-number (log higher-is-better).

    The gold-standard experimental stability metric for OER catalysts.
    Default range [10³, 10⁷] (design choice) is meant to span reported
    values, from dissolving metals to the most stable Ir oxides; check it
    against the values in your data.
    """
    import math

    log_lo = int(round(math.log10(x_min)))
    log_hi = int(round(math.log10(x_max)))
    return DescriptorSpec(
        name="S_number",
        units="dimensionless",
        scoring="higher_is_better_log",
        params={"x_min": x_min, "x_max": x_max},
        direction="higher_better",
        description=(
            "Stability number S = moles(product) / moles(dissolved); "
            "operando ICP-MS / SFC measurement (Cherevko-Mayrhofer 2018). "
            f"Log-normalised on [10^{log_lo}, 10^{log_hi}]."
        ),
        references=(
            "Geiger, S. et al. Nat. Catal. 1, 508 (2018)",
            "Cherevko, S. et al. Catal. Today 262, 170 (2016)",
        ),
    )
