"""CO₂RR - CO₂ Reduction Reaction, C₂ (ethylene / ethanol) pathway.

::

    2 CO2 + 12 H+ + 12 e- → C2H4 + 4 H2O      U_eq ≈ +0.08 V vs RHE
    Operating: U_op ≈ -1.1 V vs RHE, pH_op = 7-13.

The C₂ pathway requires **C–C coupling** between two CO-derived
intermediates. This is largely a Cu-only story, with selectivity steered
by step density / coordination number (Sargent et al.). Faceted nanoparticles,
grain boundaries, and oxide-derived Cu (OD-Cu) all bias toward C₂.

Activity descriptors
--------------------
1. **ΔE_CO** - same primary descriptor as the CH₄ pathway (gas-phase CO ref,
   more negative = stronger; Cu sits near x_star ≈ −0.6 eV - strong enough to
   retain CO for C–C coupling, not so strong it poisons). We use ΔE rather than
   ΔG to match the Peterson-Nørskov plotting convention for C₂. σ = 0.25 eV.
2. **step_density** - higher-is-better dimensionless metric (e.g.
   fraction of step sites among surface sites, or 1/CN_avg). Default
   range [0.0, 0.5]; covers flat (111) (≈ 0) up to step-rich
   nanoparticles (≈ 0.4-0.5). Sargent group's Adv. Sci. 2022 reviews
   discuss this scaling.

Aggregated by ``geometric_mean``: both must hold for selective C-C coupling.

Stability - Cu reconstruction (more severe at higher η)
-------------------------------------------------------
At U_op = -1.1 V the Cu surface reconstructs aggressively. We use
bulk-Pourbaix at -1.0 V as a conservative proxy.

Cost
----
Cu, OD-Cu, doped-Cu - all non-critical, ~$10/kg.

Foundational references
-----------------------
- Nitopi, S. et al. *Chem. Rev.* **119**, 7610 (2019). DOI: 10.1021/acs.chemrev.8b00705.
- Peterson, A. A.; Nørskov, J. K. *J. Phys. Chem. Lett.* **3**, 251 (2012).
  DOI: 10.1021/jz201461p.
- Hori, Y. *Modern Aspects of Electrochemistry*, vol. 42 (Springer, 2008).
- Sargent group reviews on Cu morphology / step density (Wang et al. 2020-2022).

Notes
-----
The default treats step_density as a separate measured input; if not
available, drop it via:

    cfg = co2rr_c2.default_config()
    cfg = ReactionConfig(..., pillars={
        "activity": PillarSpec("activity", (cfg.activity.descriptors[0],)),
        ...,
    })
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
    descriptor_co = DescriptorSpec(
        name="dE_CO",
        units="eV",
        scoring="volcano_linear",
        params={"x_star": -0.6, "sigma": 0.25},
        direction="volcano",
        description=(
            "ΔE_CO primary descriptor for Cu C–C coupling (gas-phase CO ref, "
            "more negative = stronger; Peterson-Nørskov 2012). Apex −0.6 eV "
            "(strong-binding Cu side), σ 0.25 eV."
        ),
        references=(
            "Peterson, A. A. & Nørskov, J. K. JPCL 3, 251 (2012), DOI 10.1021/jz201461p",
            "Nitopi, S. et al. Chem. Rev. 119, 7610 (2019), DOI 10.1021/acs.chemrev.8b00705",
        ),
    )
    descriptor_steps = DescriptorSpec(
        name="step_density",
        units="dimensionless",
        scoring="higher_is_better_linear",
        params={"x_min": 0.0, "x_max": 0.5},
        direction="higher_better",
        description=(
            "Step / under-coordinated-site density on the surface; higher "
            "values favour C–C coupling (Sargent group, Adv. Sci. 2022)."
        ),
        references=("Nitopi, S. et al. Chem. Rev. 119, 7610 (2019), DOI 10.1021/acs.chemrev.8b00705",),
    )

    stability = bulk_pourbaix_descriptor(U_op_V_RHE=-1.0, pH_op=7.0, tau=0.05)

    return ReactionConfig(
        name="CO2RR",
        pathway="C2",
        equilibrium_potential=0.08,
        operating_conditions={
            "U_op_V_RHE": -1.1,
            "pH_op": 7.0,
            "T_K": T_K_STANDARD,
        },
        pillars={
            "activity": PillarSpec(
                name="activity",
                descriptors=(descriptor_co, descriptor_steps),
                aggregator="geometric_mean",
                aggregator_weights=(0.6, 0.4),
            ),
            "stability": PillarSpec(name="stability", descriptors=(stability,)),
            "cost": PillarSpec(
                name="cost",
                descriptors=(
                    cost_descriptor(x_min=1.0, x_max=200_000.0),
                    hhi_descriptor(),
                ),
                aggregator="weighted_sum",
                aggregator_weights=(0.7, 0.3),
            ),
        },
        default_weights=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        description=(
            "CO2RR → C2H4 (ethylene). Cu-centric pathway requiring CO binding "
            "AND step density; geomean activity. Reconstruction-prone."
        ),
        references=(
            "Nitopi, S. et al. Chem. Rev. 119, 7610 (2019), DOI 10.1021/acs.chemrev.8b00705",
            "Peterson, A. A. & Nørskov, J. K. JPCL 3, 251 (2012), DOI 10.1021/jz201461p",
            "Hori, Y. Modern Aspects of Electrochemistry vol. 42 (2008)",
        ),
    )
