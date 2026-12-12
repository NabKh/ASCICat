"""ORR - Oxygen Reduction Reaction (4-electron, fuel-cell cathode).

::

    O2 + 4 H+ + 4 e- → 2 H2O     U_eq = 1.23 V vs RHE
    Operating: U_op ≈ 0.85 V vs RHE (PEMFC cathode), pH_op = 0.

Activity descriptor
-------------------
ΔG_OH* is the canonical descriptor on metals (Nørskov 2004). Pt(111)
sits at ΔG_OH* ≈ 0.82 eV and binds OH about 0.1 eV too strongly - hence
the Pt-Ni / Pt-Co alloy story (Stamenkovic 2007; Greeley et al. 2009). The
volcano apex therefore lies at the slightly weaker-binding value
ΔG_OH* ≈ 0.92 eV, which is the default we use (σ = 0.20 eV, a design
choice); users with another convention can override.

Stability - surface Pourbaix awareness
--------------------------------------
ORR is *cathodic* but operates at 0.7-0.9 V vs RHE - Pt itself slowly
dissolves under PEMFC duty cycles, and at the ORR onset potential the Pt
surface is partially *OH-covered (Hansen-Rossmeisl 2008). For the default
config we use bulk-Pourbaix at U_op = 0.85 V; ideally the activity
descriptor would be evaluated on the surface-Pourbaix-determined
*OH-covered surface, but that's a workflow extension we leave to the user.

Cost - fuel-cell economics
--------------------------
Mass-activity ($/kW) is the industry-relevant metric - but $/kg is what
USGS publishes. For the default we use $/kg with HHI; users with
specific-activity (A/cm²_ECSA) data should override the cost descriptor
to ``$/m²_ECSA`` for direct fuel-cell-cost coupling.

Foundational references
-----------------------
- Nørskov et al. *J. Phys. Chem. B* **108**, 17886 (2004). DOI: 10.1021/jp047349j.
- Hansen, H. A.; Rossmeisl, J.; Nørskov, J. K. *Phys. Chem. Chem. Phys.* **10**, 3722 (2008).
- Greeley, J. et al. *Nat. Chem.* **1**, 552 (2009). DOI: 10.1038/nchem.367.
- Stamenkovic et al. *Science* **315**, 493 (2007) - Pt₃Ni(111).
- Stamenkovic et al. *Nat. Mater.* **16**, 57 (2017) - mass-activity discussion.
"""

from __future__ import annotations

from ascicat.reactions._common import (
    T_K_STANDARD,
    bulk_pourbaix_descriptor,
    cost_descriptor,
    critical_mineral_guard,
    hhi_descriptor,
)
from ascicat.spec import DescriptorSpec, PillarSpec, ReactionConfig


def default_config() -> ReactionConfig:
    activity = DescriptorSpec(
        name="dG_OH",
        units="eV",
        scoring="volcano_linear",
        params={"x_star": 0.92, "sigma": 0.20},
        direction="volcano",
        uncertainty_column="dG_OH_sigma",
        description=(
            "ΔG_OH* canonical ORR descriptor (Nørskov 2004). Pt(111) sits at "
            "ΔG_OH ≈ 0.82 eV - about 0.10 eV too strong (Stamenkovic 2007). "
            "Volcano apex therefore at ΔG_OH ≈ 0.92 eV (slightly weaker than "
            "Pt); σ = 0.20 eV. Pt-Ni / Pt-Co alloys move toward this apex."
        ),
        references=(
            "Nørskov, J. K. et al. J. Phys. Chem. B 108, 17886 (2004)",
            "Stamenkovic, V. R. et al. Science 315, 493 (2007)",
            "Hansen, H. A. & Rossmeisl, J. PCCP 10, 3722 (2008)",
        ),
    )

    stability = bulk_pourbaix_descriptor(U_op_V_RHE=0.85, pH_op=0.0, tau=0.05)

    return ReactionConfig(
        name="ORR",
        pathway=None,
        equilibrium_potential=1.23,
        operating_conditions={
            "U_op_V_RHE": 0.85,
            "pH_op": 0.0,
            "T_K": T_K_STANDARD,
        },
        pillars={
            "activity": PillarSpec(name="activity", descriptors=(activity,)),
            "stability": PillarSpec(name="stability", descriptors=(stability,)),
            "cost": PillarSpec(
                name="cost",
                descriptors=(
                    cost_descriptor(x_min=10.0, x_max=200_000.0),
                    hhi_descriptor(),
                ),
                aggregator="weighted_sum",
                aggregator_weights=(0.7, 0.3),
                guards=(critical_mineral_guard(fails_score=0.8),),
            ),
        },
        default_weights=(0.40, 0.30, 0.30),
        description=(
            "ORR cathode (PEMFC). ΔG_OH* volcano with apex 0.92 eV, about "
            "0.1 eV weaker binding than Pt(111), + "
            "bulk-Pourbaix at PEMFC operating potential. Cost penalty on "
            "US-critical metals (Pt, Pd, Co)."
        ),
        references=(
            "Nørskov, J. K. et al. J. Phys. Chem. B 108, 17886 (2004)",
            "Stamenkovic, V. R. et al. Science 315, 493 (2007)",
            "Stamenkovic, V. R. et al. Nat. Mater. 16, 57 (2017)",
        ),
    )
