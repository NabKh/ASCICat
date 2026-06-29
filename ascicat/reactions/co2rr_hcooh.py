"""CO₂RR - CO₂ Reduction Reaction, HCOOH (formate) pathway.

::

    CO2 + 2 H+ + 2 e- → HCOOH     U_eq = -0.12 V vs RHE
    Operating: U_op ≈ -0.7 V vs RHE, pH_op = 7.

Activity descriptor - ΔG_OCHO*. The OCHO intermediate (formate-bound
through the carbon to a metal that prefers oxygen-down adsorption) is
the divergence point from the *COOH-via-CO branch (Hansen 2013).
p- and post-transition metals - Bi, Sn, Pb, In - are the textbook hits;
they bind oxygen end-on and avoid the CO trap. Volcano apex around
ΔG_OCHO* ≈ −0.4 eV with σ = 0.2 eV (Hansen 2013 trends).

Selectivity - vs CO and H2
--------------------------
Two selectivity competitors: CO (via *COOH; suppressed when
ΔG_OCHO − ΔG_COOH < 0, i.e. *OCHO is the more stable intermediate) and
HER (via *H; suppressed when ΔG_H is weakly bound). Users with these
columns can compose them as additional descriptors or guards.

Stability - mild but cathodic Bi-Sn pitfalls
--------------------------------------------
Bi, Sn metals are stable cathodically; Pb has toxicity concerns
(out-of-scope here but flagged for embodied-CO₂ / regulation reviewers).
Default uses bulk-Pourbaix at the cathodic operating point.

Cost - favourable
-----------------
Bi, Sn, Pb all non-critical (US 2025), low $/kg. In is on the US 2025
critical list (electronics use), so default keeps the soft critical
guard off - turn it on for In-strict screens.

Foundational references
-----------------------
- Hansen, H. A. et al. *J. Phys. Chem. Lett.* **4**, 388 (2013).
  DOI: 10.1021/jz3021155.
- Peterson, A. A. & Nørskov, J. K. *J. Phys. Chem. Lett.* **3**, 251 (2012).
  DOI: 10.1021/jz201461p.
- Nitopi, S. et al. *Chem. Rev.* **119**, 7610 (2019). DOI: 10.1021/acs.chemrev.8b00705.
  (U_eq = -0.12 V vs RHE for CO2 → HCOOH, Table 2.)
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
        name="dG_OCHO",
        units="eV",
        scoring="volcano_linear",
        params={"x_star": -0.4, "sigma": 0.2},
        direction="volcano",
        description=(
            "ΔG_OCHO* - formate-binding selectivity descriptor (Hansen 2013). "
            "Bi, Sn, Pb hits sit near apex −0.4 eV, σ 0.2 eV."
        ),
        references=(
            "Hansen, H. A. et al. JPCL 4, 388 (2013), DOI 10.1021/jz3021155",
            "Peterson, A. A. & Nørskov, J. K. JPCL 3, 251 (2012), DOI 10.1021/jz201461p",
        ),
    )

    stability = bulk_pourbaix_descriptor(U_op_V_RHE=-0.7, pH_op=7.0, tau=0.05)

    return ReactionConfig(
        name="CO2RR",
        pathway="HCOOH",
        equilibrium_potential=-0.12,
        operating_conditions={
            "U_op_V_RHE": -0.7,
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
            "CO2RR → HCOOH (formate). ΔG_OCHO* volcano; Bi/Sn/Pb candidates."
        ),
        references=(
            "Hansen, H. A. et al. JPCL 4, 388 (2013), DOI 10.1021/jz3021155",
            "Nitopi, S. et al. Chem. Rev. 119, 7610 (2019), DOI 10.1021/acs.chemrev.8b00705",
        ),
    )
