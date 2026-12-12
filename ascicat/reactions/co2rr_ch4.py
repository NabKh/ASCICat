"""CO₂RR - CO₂ Reduction Reaction, CH₄ / CH₃OH (CHO pathway).

::

    CO2 + 8 H+ + 8 e- → CH4 + 2 H2O     U_eq ≈ +0.17 V vs RHE
    CO2 + 6 H+ + 6 e- → CH3OH + H2O    U_eq ≈ +0.02 V vs RHE
    Operating: U_op ≈ -1.0 V vs RHE, pH_op = 7.

Cu is the **only** elemental metal that reduces CO further to CH₄ /
hydrocarbons / CH₃OH at non-trivial rate. The pathway proceeds via
*CHO (or *COH) after CO is bound - so the CHO intermediate's binding
energy is the canonical descriptor.

Activity descriptors
--------------------
Two-descriptor pillar to capture Cu's unique position:

1. **ΔG_CHO*** - primary descriptor, volcano apex around −0.48 eV,
   σ = 0.15 eV (approximate starting values; design choices, not taken
   from a literature table).
2. **ΔG_CO*** - secondary descriptor (gas-phase CO ref, more negative =
   stronger). Cu's specialness is CO bound *strongly enough to be reduced
   further* but not so strongly it poisons, so a CO-binding window of
   x_star ≈ −0.6 eV (approximate, guided by Peterson-Nørskov 2012 trends) with broader σ = 0.3 eV
   captures the "neither Pt nor Ag" sweet spot. This is *more* negative
   (stronger) than the CO-product optimum in ``co2rr_co`` (≈ −0.4 eV),
   because deeper reduction requires CO to stay bound.

Aggregated by ``geometric_mean`` so a candidate that fails on either CHO
or CO binding gets penalised (the unique Cu story is "both are right").

Stability - Cu reconstruction
-----------------------------
Cu reconstructs at cathodic potentials (CuO → Cu, then surface step
formation, defect proliferation). This isn't a thermodynamic dissolution
issue but a morphological one - bulk-Pourbaix can flag it via
ΔG_pbx > 0 for Cu(II) species. Default uses bulk-Pourbaix at U=-1.0 V.

Cost - favourable
-----------------
Cu is on the US 2025 critical-minerals list but cheap (~$10/kg) and
abundant. Bi-doped Cu, Ag-Cu alloys sit in the same cost regime.

Foundational references
-----------------------
- Peterson, A. A.; Nørskov, J. K. *J. Phys. Chem. Lett.* **3**, 251 (2012).
  DOI: 10.1021/jz201461p.
- Peterson, A. A. et al. *Energy Environ. Sci.* **3**, 1311 (2010).
  DOI: 10.1039/c0ee00071j.
- Kuhl, K. P. et al. *Energy Environ. Sci.* **5**, 7050 (2012). DOI: 10.1039/c2ee21234j.
- Nitopi, S. et al. *Chem. Rev.* **119**, 7610 (2019). DOI: 10.1021/acs.chemrev.8b00705.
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
    descriptor_cho = DescriptorSpec(
        name="dG_CHO",
        units="eV",
        scoring="volcano_linear",
        params={"x_star": -0.48, "sigma": 0.15},
        direction="volcano",
        description=(
            "ΔG_CHO* primary descriptor (Peterson 2010, "
            "Peterson-Nørskov 2012). Apex −0.48 eV, σ 0.15 eV."
        ),
        references=(
            "Peterson, A. A. et al. EES 3, 1311 (2010), DOI 10.1039/c0ee00071j",
            "Peterson, A. A. & Nørskov, J. K. JPCL 3, 251 (2012), DOI 10.1021/jz201461p",
        ),
    )
    descriptor_co = DescriptorSpec(
        name="dG_CO",
        units="eV",
        scoring="volcano_linear",
        params={"x_star": -0.6, "sigma": 0.3},
        direction="volcano",
        description=(
            "ΔG_CO* secondary descriptor (gas-phase CO ref, more negative = "
            "stronger) capturing Cu's strong-but-not-poisoning CO binding "
            "(Peterson-Nørskov 2012). Apex −0.6 eV (more negative than the "
            "co2rr_co product optimum ≈ −0.4 eV), σ 0.3 eV."
        ),
        references=("Peterson, A. A. & Nørskov, J. K. JPCL 3, 251 (2012), DOI 10.1021/jz201461p",),
    )

    stability = bulk_pourbaix_descriptor(U_op_V_RHE=-1.0, pH_op=7.0, tau=0.05)

    return ReactionConfig(
        name="CO2RR",
        pathway="CH4",
        equilibrium_potential=0.17,
        operating_conditions={
            "U_op_V_RHE": -1.0,
            "pH_op": 7.0,
            "T_K": T_K_STANDARD,
        },
        pillars={
            "activity": PillarSpec(
                name="activity",
                descriptors=(descriptor_cho, descriptor_co),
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
            "CO2RR → CH4 / CH3OH (CHO pathway). Two-descriptor activity "
            "(ΔG_CHO + ΔG_CO, geomean) for Cu uniqueness. Cu friendly cost."
        ),
        references=(
            "Peterson, A. A. et al. EES 3, 1311 (2010), DOI 10.1039/c0ee00071j",
            "Peterson, A. A. & Nørskov, J. K. JPCL 3, 251 (2012), DOI 10.1021/jz201461p",
            "Nitopi, S. et al. Chem. Rev. 119, 7610 (2019), DOI 10.1021/acs.chemrev.8b00705",
        ),
    )
