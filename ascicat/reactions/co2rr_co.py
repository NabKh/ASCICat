"""CO₂RR - CO₂ Reduction Reaction, CO pathway (2-electron, 2-proton).

::

    CO2 + 2 H+ + 2 e- → CO + H2O     U_eq = -0.10 V vs RHE
    Operating: U_op ≈ -0.5 V vs RHE, pH_op = 7 (bicarbonate buffer typical).

Activity descriptor - ΔG_CO* (gas-phase CO as the zero reference, so **more
negative = stronger binding**; use ΔE_CO* on the same reference if free-energy
corrections aren't available). The CO-evolution volcano apex is on the
**weak-binding side**: Ag and Au sit near optimum because their CO binding is
weak enough to desorb CO as the product. Stronger (more negative) CO binders
keep CO bound and either reduce it further (Cu) or poison (Pt). For the
CO-product target the apex is x_star ≈ −0.4 eV with σ ≈ 0.3 eV.

Convention note - this apex is *less* negative (weaker) than the CH₄/C₂ (Cu)
optimum in ``co2rr_ch4`` / ``co2rr_c2`` (x_star ≈ −0.6 eV), consistent with the
CO-binding order Au < Ag < Cu < Pt: deeper reduction needs CO to stay bound, so
its optimum lies at *stronger* binding than CO evolution. These apex magnitudes
(co2rr_co ≈ −0.4 eV, co2rr_ch4/c2 ≈ −0.6 eV) are approximate starting
values (design choices) guided by the trends of Peterson-Nørskov 2012 and
Hansen 2013, not values taken from a table in those papers. They depend on
facet, functional and energy reference (ΔG versus ΔE), so only the relative
ordering (Cu more negative than Au/Ag) is the load-bearing claim; match the
apex to the convention of your data and check it with the sensitivity tools.

Selectivity - formate (HCOOH) competition
-----------------------------------------
The principal selectivity branch at low overpotential is CO vs HCOOH:
catalysts that bind *COOH preferentially go to CO; those that bind
*OCHO preferentially go to HCOOH (Hansen 2013). Users with both
ΔG_COOH and ΔG_OCHO columns can compose a selectivity guard via
``binary_guard`` on ``dG_OCHO_minus_dG_COOH``; the default config does
not assume this column is present.

Stability - mild
----------------
Cathodic operation (~ −0.5 V vs RHE) is mild for most metals. Ag and Au
are noble enough; Cu reconstructs but rarely dissolves. Default uses
bulk-Pourbaix at the operating potential as a soft check.

Cost - favourable
-----------------
Cu and Ag are on the US 2025 critical-minerals list but cheap per kg
(Cu about $10/kg); Au is more expensive but not PGM-tier. Default cost
ranges reflect this; no critical guard is applied by default.

Foundational references
-----------------------
- Peterson, A. A.; Nørskov, J. K. *J. Phys. Chem. Lett.* **3**, 251 (2012).
  DOI: 10.1021/jz201461p.
- Hansen, H. A. et al. *J. Phys. Chem. Lett.* **4**, 388 (2013).
- Nitopi, S. et al. *Chem. Rev.* **119**, 7610 (2019).
- Kuhl, K. P. et al. *Energy Environ. Sci.* **5**, 7050 (2012).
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
    activity = DescriptorSpec(
        name="dG_CO",
        units="eV",
        scoring="volcano_linear",
        params={"x_star": -0.4, "sigma": 0.3},
        direction="volcano",
        description=(
            "ΔG_CO* (or ΔE_CO*; gas-phase CO ref, more negative = stronger) - "
            "Peterson-Nørskov 2012 CO2RR descriptor. Apex −0.4 eV (weak-binding "
            "side): Ag, Au desorb CO; stronger binders go to deeper reduction "
            "(Cu) or poison (Pt). Cu's optimum is more negative - see co2rr_ch4/c2. "
            "Apex and width are design choices, not values from a published table."
        ),
        references=(
            "Peterson, A. A. & Nørskov, J. K. JPCL 3, 251 (2012), DOI 10.1021/jz201461p",
            "Hansen, H. A. et al. JPCL 4, 388 (2013), DOI 10.1021/jz3021155",
        ),
    )

    stability = bulk_pourbaix_descriptor(U_op_V_RHE=-0.5, pH_op=7.0, tau=0.05)

    return ReactionConfig(
        name="CO2RR",
        pathway="CO",
        equilibrium_potential=-0.10,
        operating_conditions={
            "U_op_V_RHE": -0.5,
            "pH_op": 7.0,
            "T_K": T_K_STANDARD,
        },
        pillars={
            "activity": PillarSpec(name="activity", descriptors=(activity,)),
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
            "CO2RR → CO. ΔG_CO* volcano (apex −0.4 eV, weak-binding side); Ag, Au near optimum. "
            "Cathodic stability via bulk Pourbaix. Cu friendly cost."
        ),
        references=(
            "Peterson, A. A. & Nørskov, J. K. JPCL 3, 251 (2012), DOI 10.1021/jz201461p",
            "Hansen, H. A. et al. JPCL 4, 388 (2013), DOI 10.1021/jz3021155",
            "Nitopi, S. et al. Chem. Rev. 119, 7610 (2019), DOI 10.1021/acs.chemrev.8b00705",
        ),
    )
