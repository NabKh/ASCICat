"""HER - Hydrogen Evolution Reaction (acidic and alkaline).

::

    2 H+  + 2 e-  → H2     (acid)
    2 H2O + 2 e-  → H2 + 2 OH-   (alkaline)
    U_eq = 0.00 V vs RHE.

Activity descriptor - Gibbs free energy of H adsorption ΔG_H, CHE-corrected
(Nørskov et al. 2004). Volcano apex at ΔG_H ≈ 0 eV with σ ≈ 0.15 eV
tolerance. With the standard correction ΔG_H ≈ ΔE_H + 0.24 eV (Nørskov et al.
2005), the electronic-energy optimum is ΔE_H ≈ −0.24 eV; data given as
electronic energies need the apex on that scale (for example ΔE_H = −0.27 eV,
i.e. ΔG_H ≈ −0.03 eV, as adopted by Tran & Ulissi 2018 and Oguz et al. 2025).

Note on the volcano width - σ = 0.15 eV follows the half-width of the HER
window used by Oguz et al. (2025); it is a design choice. It is deliberately
narrow; for screening against noisy measured performance a wider or Gaussian
volcano may discriminate better. This is exactly the kind of choice the
sensitivity analysis is designed to expose - sweep it rather than trusting
one value.

Stability descriptor - surface energy γ (legacy default; cathodic conditions
are mild for most metals so a thermodynamic proxy is acceptable here).
Bulk-Pourbaix stability can be used instead when the dataframe carries the
column: replace the stability pillar with ``cfg.with_pillar("stability", ...)``
built from ``reactions._common.bulk_pourbaix_descriptor``.

Cost - material price + HHI supply concentration. PGM-free is the active
research front (2024-26): Ni-Mo, Co-P, MoS₂ candidates beat Pt on cost
even when activity is 10× worse.

Foundational references
-----------------------
- Greeley et al. *Nat. Mater.* **5**, 909 (2006). DOI: 10.1038/nmat1752.
- Nørskov et al. *J. Electrochem. Soc.* **152**, J23 (2005). DOI: 10.1149/1.1856988.
- Nørskov et al. *J. Phys. Chem. B* **108**, 17886 (2004). DOI: 10.1021/jp047349j.
- Seh et al. *Science* **355**, eaad4998 (2017). DOI: 10.1126/science.aad4998.
"""

from __future__ import annotations

from ascicat.reactions._common import (
    T_K_STANDARD,
    cost_descriptor,
    hhi_descriptor,
    surface_energy_descriptor,
)
from ascicat.spec import DescriptorSpec, PillarSpec, ReactionConfig


def default_config(*, alkaline: bool = False) -> ReactionConfig:
    """Return the default ReactionConfig for HER.

    Parameters
    ----------
    alkaline : bool, optional
        If ``True``, set ``operating_conditions['pH_op'] = 14`` (alkaline
        electrolyte). Default ``False`` (acidic, pH 0). The activity and
        stability defaults are otherwise unchanged: experimentally the
        ΔG_H volcano applies similarly in both regimes (Sheng et al.,
        *Nat. Commun.* **6**, 5848 (2015), referenced in Seh 2017).
    """
    activity = DescriptorSpec(
        name="dG_H",
        units="eV",
        scoring="volcano_linear",
        params={"x_star": 0.0, "sigma": 0.15},
        direction="volcano",
        uncertainty_column="dG_H_sigma",
        description=(
            "Gibbs free energy of H* adsorption (CHE-corrected). Sabatier "
            "optimum at ΔG_H = 0 eV (thermoneutral); σ = 0.15 eV tolerance "
            "(design choice; half-width of the window of Oguz et al. 2025)."
        ),
        references=(
            "Nørskov, J. K. et al. J. Electrochem. Soc. 152, J23 (2005)",
            "Nørskov, J. K. et al. J. Phys. Chem. B 108, 17886 (2004)",
        ),
    )

    stability = surface_energy_descriptor(x_min=0.1, x_max=5.0)

    cost = cost_descriptor(x_min=0.5, x_max=200_000.0)
    hhi = hhi_descriptor()

    return ReactionConfig(
        name="HER",
        pathway="alkaline" if alkaline else "acid",
        equilibrium_potential=0.0,
        operating_conditions={
            "U_op_V_RHE": 0.0,
            "pH_op": 14.0 if alkaline else 0.0,
            "T_K": T_K_STANDARD,
        },
        pillars={
            "activity": PillarSpec(name="activity", descriptors=(activity,)),
            "stability": PillarSpec(name="stability", descriptors=(stability,)),
            "cost": PillarSpec(
                name="cost",
                descriptors=(cost, hhi),
                aggregator="weighted_sum",
                aggregator_weights=(0.7, 0.3),
            ),
        },
        default_weights=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        description=(
            "HER acidic (default) - ΔG_H volcano + γ + ($/kg, HHI). "
            "Alkaline variant available via ``default_config(alkaline=True)``."
        ),
        references=(
            "Greeley, J. et al. Nat. Mater. 5, 909 (2006)",
            "Nørskov, J. K. et al. J. Electrochem. Soc. 152, J23 (2005)",
            "Seh, Z. W. et al. Science 355, eaad4998 (2017)",
        ),
    )
