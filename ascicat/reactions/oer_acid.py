"""OER - Oxygen Evolution Reaction, acidic.

::

    2 H2O → O2 + 4 H+ + 4 e-     U_eq = 1.23 V vs RHE
    Operating: U_op ≈ 1.5 V vs RHE, pH_op = 0 (PEM electrolyzer).

Acidic OER is the **central stability problem** of the entire field:
only IrO₂ - and (sometimes) RuO₂ - survive U > 1.5 V at pH 0 with S-number
> 10⁵. Most other oxides dissolve. This is why iridium dominates PEM
electrolyzer capex despite being one of the rarest noble metals
(US-critical 2025; HHI 7315 with the bundled production shares).

Activity descriptors
--------------------
Two-descriptor pillar combining the canonical scaling-relation descriptor
and the operationally-relevant overpotential:

1. **ΔG_O − ΔG_OH** - Man-Rossmeisl 2011 universal volcano. Apex at
   ΔG_O − ΔG_OH ≈ 1.6 eV, σ ≈ 0.4 eV. The 0.37-V minimum theoretical
   overpotential is a *consequence* of the 3.2-eV thermodynamic ladder
   from the *OOH–*OH scaling relation (a fundamental, descriptor-set
   limitation, not a catalyst limitation).
2. **η_theo** - theoretical overpotential = max ΔG_step − 1.23 V.
   ``lower_is_better_linear`` between 0.37 V (scaling-floor minimum) and
   1.0 V (poor catalyst).

Aggregated by ``geometric_mean`` so a candidate weak in either descriptor
gets penalised proportionally - a single very-strong descriptor cannot
hide a weakness in the other.

Stability - multi-pronged
-------------------------
1. **Bulk Pourbaix at (1.5 V, pH 0)** - the *electrochemical* stability
   discriminator. Materials Project Pourbaix module (Persson 2012,
   Singh 2017).
2. **S-number** - Cherevko-Mayrhofer 2018 operando dissolution metric;
   the experimental standard for dissolution stability. The scoring
   bracket [10³, 10⁷] is a design choice meant to span reported values.
3. **Critical-mineral guard** - soft penalty on US-2025-critical elements
   (Ir, Ru, Pt). Set ``fails_score=0.0`` for strict PGM-free screens.

Foundational references
-----------------------
- Man, I. C. et al. *ChemCatChem* **3**, 1159 (2011). DOI: 10.1002/cctc.201000397.
- Geiger, S. et al. *Nat. Catal.* **1**, 508 (2018). DOI: 10.1038/s41929-018-0085-6.
- Persson, K. A. et al. *Phys. Rev. B* **85**, 235438 (2012).
- Singh, A. K. et al. *Chem. Mater.* **29**, 10159 (2017).
- Cherevko, S. et al. *Catal. Today* **262**, 170 (2016).
"""

from __future__ import annotations

from ascicat.reactions._common import (
    T_K_STANDARD,
    bulk_pourbaix_descriptor,
    cost_descriptor,
    critical_mineral_guard,
    hhi_descriptor,
    s_number_descriptor,
)
from ascicat.spec import DescriptorSpec, PillarSpec, ReactionConfig


def default_config() -> ReactionConfig:
    """Return the default ReactionConfig for acidic OER."""

    # ---- activity: 2-descriptor geometric-mean ----
    descriptor_volcano = DescriptorSpec(
        name="dG_O_minus_dG_OH",
        units="eV",
        scoring="volcano_linear",
        params={"x_star": 1.6, "sigma": 0.4},
        direction="volcano",
        description=(
            "ΔG_O* − ΔG_OH* universal OER descriptor (Man-Rossmeisl 2011). "
            "Apex 1.6 eV, σ 0.4 eV. The 3.2 eV scaling ladder sets a hard "
            "η_theo floor of ≈ 0.37 V."
        ),
        references=(
            "Man, I. C. et al. ChemCatChem 3, 1159 (2011)",
            "Rossmeisl, J. et al. Chem. Phys. 319, 178 (2005)",
        ),
    )
    descriptor_eta = DescriptorSpec(
        name="eta_theo",
        units="V",
        scoring="lower_is_better_linear",
        params={"x_min": 0.37, "x_max": 1.0},
        direction="lower_better",
        description=(
            "Theoretical overpotential η = max ΔG_step − 1.23 V. Floor 0.37 V "
            "from the *OOH–*OH scaling relation."
        ),
        references=("Man, I. C. et al. ChemCatChem 3, 1159 (2011)",),
    )
    activity_pillar = PillarSpec(
        name="activity",
        descriptors=(descriptor_volcano, descriptor_eta),
        aggregator="geometric_mean",
        aggregator_weights=(0.5, 0.5),
    )

    # ---- stability: bulk Pourbaix + S-number ----
    pourbaix = bulk_pourbaix_descriptor(U_op_V_RHE=1.5, pH_op=0.0, tau=0.05)
    s_number = s_number_descriptor(x_min=1e3, x_max=1e7)
    stability_pillar = PillarSpec(
        name="stability",
        descriptors=(pourbaix, s_number),
        aggregator="geometric_mean",
        aggregator_weights=(0.5, 0.5),
    )

    # ---- cost: $/kg + HHI + critical-minerals guard ----
    # PGM-dominated landscape: tighten lower bound to $100/kg
    cost_pillar = PillarSpec(
        name="cost",
        descriptors=(
            cost_descriptor(x_min=100.0, x_max=300_000.0),
            hhi_descriptor(),
        ),
        aggregator="weighted_sum",
        aggregator_weights=(0.7, 0.3),
        guards=(critical_mineral_guard(fails_score=0.7),),
    )

    return ReactionConfig(
        name="OER",
        pathway="acid",
        equilibrium_potential=1.23,
        operating_conditions={
            "U_op_V_RHE": 1.5,
            "pH_op": 0.0,
            "T_K": T_K_STANDARD,
        },
        pillars={
            "activity": activity_pillar,
            "stability": stability_pillar,
            "cost": cost_pillar,
        },
        # Skew weights toward stability - acidic OER is the iridium problem.
        default_weights=(0.30, 0.45, 0.25),
        description=(
            "Acidic OER (PEM electrolyzer). Activity = ΔG_O−ΔG_OH × η_theo "
            "(geomean). Stability = bulk Pourbaix at 1.5 V/pH 0 × S-number "
            "(geomean). Cost = $/kg + HHI with US-critical soft guard."
        ),
        references=(
            "Man, I. C. et al. ChemCatChem 3, 1159 (2011)",
            "Geiger, S. et al. Nat. Catal. 1, 508 (2018)",
            "Singh, A. K. et al. Chem. Mater. 29, 10159 (2017)",
            "Seh, Z. W. et al. Science 355, eaad4998 (2017)",
        ),
    )
