"""OER - Oxygen Evolution Reaction, alkaline.

::

    4 OH- → O2 + 2 H2O + 4 e-     U_eq = 1.23 V vs RHE
    Operating: U_op ≈ 1.5 V vs RHE, pH_op = 14 (AEM electrolyzer / alkaline cell).

Far more permissive than acidic OER: NiFe-(OOH), Co-based, even Fe-doped Ni
oxides survive operando. The stability story shifts from corrosion to
**morphological reconstruction** (Co/Ni oxides convert to oxyhydroxides
during conditioning - not a death blow, often actually the active phase).

Activity descriptor
-------------------
Same scaling-relation descriptor as acidic OER (ΔG_O − ΔG_OH) - the
Man-Rossmeisl universality holds across pH for the elementary-step ladder.
Optimum 1.6 eV, σ 0.4 eV. η_theo as second descriptor.

Stability descriptors
---------------------
Bulk Pourbaix at (1.5 V, pH 14) - qualitatively different from acidic
because Ni, Co, Fe oxides are stable in this regime. S-number is less
broadly available for alkaline OER, so we drop it from the default
(re-add via PillarSpec replacement when the user has S-number data).

Cost - relaxed
--------------
Ni, Fe, Co are all non-PGM. Co is on both the US 2025 and EU CRM 2023
critical-minerals lists; Ni and Cu were added in 2023/2025 revisions.
Wider cost range than acidic OER; no critical-minerals guard by default.

Foundational references
-----------------------
- Man, I. C. et al. *ChemCatChem* **3**, 1159 (2011). DOI: 10.1002/cctc.201000397.
- Suntivich, J. et al. *Science* **334**, 1383 (2011). DOI: 10.1126/science.1212858
  (e_g-occupancy descriptor; users with perovskite libraries should consider adding it).
- Stamenkovic, V. R. et al. *Nat. Mater.* **16**, 57 (2017) - electrochemical interfaces, alkaline kinetics.
"""

from __future__ import annotations

from ascicat.reactions._common import (
    T_K_STANDARD,
    bulk_pourbaix_descriptor,
    cost_descriptor,
    hhi_descriptor,
)
from ascicat.spec import DescriptorSpec, PillarSpec, ReactionConfig


def default_config() -> ReactionConfig:
    descriptor_volcano = DescriptorSpec(
        name="dG_O_minus_dG_OH",
        units="eV",
        scoring="volcano_linear",
        params={"x_star": 1.6, "sigma": 0.4},
        direction="volcano",
        description=(
            "ΔG_O* − ΔG_OH* universal OER descriptor; same scaling-relation "
            "ladder as acidic OER (Man-Rossmeisl 2011)."
        ),
        references=("Man, I. C. et al. ChemCatChem 3, 1159 (2011), DOI 10.1002/cctc.201000397",),
    )
    descriptor_eta = DescriptorSpec(
        name="eta_theo",
        units="V",
        scoring="lower_is_better_linear",
        params={"x_min": 0.37, "x_max": 1.0},
        direction="lower_better",
        description="Theoretical OER overpotential - same floor as acidic.",
        references=("Man, I. C. et al. ChemCatChem 3, 1159 (2011), DOI 10.1002/cctc.201000397",),
    )

    pourbaix = bulk_pourbaix_descriptor(U_op_V_RHE=1.5, pH_op=14.0, tau=0.05)

    cost = cost_descriptor(x_min=0.5, x_max=200_000.0)
    hhi = hhi_descriptor()

    return ReactionConfig(
        name="OER",
        pathway="alkaline",
        equilibrium_potential=1.23,
        operating_conditions={
            "U_op_V_RHE": 1.5,
            "pH_op": 14.0,
            "T_K": T_K_STANDARD,
        },
        pillars={
            "activity": PillarSpec(
                name="activity",
                descriptors=(descriptor_volcano, descriptor_eta),
                aggregator="geometric_mean",
                aggregator_weights=(0.5, 0.5),
            ),
            "stability": PillarSpec(
                name="stability",
                descriptors=(pourbaix,),
            ),
            "cost": PillarSpec(
                name="cost",
                descriptors=(cost, hhi),
                aggregator="weighted_sum",
                aggregator_weights=(0.7, 0.3),
            ),
        },
        default_weights=(0.40, 0.30, 0.30),
        description=(
            "Alkaline OER (AEM electrolyzer). Activity ladder same as acidic "
            "OER. Stability = bulk Pourbaix at 1.5 V/pH 14. Cost relaxed; "
            "non-PGM space (Ni, Fe, Co)."
        ),
        references=(
            "Man, I. C. et al. ChemCatChem 3, 1159 (2011), DOI 10.1002/cctc.201000397",
            "Suntivich, J. et al. Science 334, 1383 (2011), DOI 10.1126/science.1212858",
            "Singh, A. K. et al. Chem. Mater. 29, 10159 (2017), DOI 10.1021/acs.chemmater.7b03980",
        ),
    )
