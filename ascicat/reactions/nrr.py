"""NRR - Nitrogen Reduction Reaction (electrochemical NH₃ synthesis).

::

    N2 + 6 H+ + 6 e- → 2 NH3     U_eq = +0.092 V vs RHE
    Operating: U_op ≈ -0.3 V vs RHE, pH_op = 7.

NRR is **the hard reaction** in computational electrocatalysis. The
selectivity problem (HER competitor) dominates real activity: most
catalysts that can in principle reduce N₂ also reduce H⁺ much faster,
making NRR's measured Faradaic efficiency near zero. A large fraction
of "successful NRR" reports from 2018-2020 failed independent validation
once Ar-control protocols were adopted (Suryanto 2019).

Activity descriptor
-------------------
**|U_L − U_eq|** (limiting-potential distance from the ideal floor) -
lower-is-better: U_L *closer* to U_eq = +0.092 V (zero overpotential) is
better. The Skúlason 2012 transition-metal screen showed even the best
candidates (Mo, Fe, Ru) require U_L ≤ -0.4 V (η ≥ 0.5 V), and the worst
binders sit ~1.5 V from the ideal. The implemented descriptor therefore
scores ``lower_is_better_linear`` on the user-supplied ``|U_L − U_eq|``
distance column with x_min=0.0 (ideal) and x_max=1.5 V (that spread).

HER suppression - guard
-----------------------
The classic NRR-vs-HER discriminator is ΔG_H − ΔG_N₂H: when this is
positive (H bound *less* favourably than N2H), HER is suppressed enough
for NRR to compete. Default ``binary_guard``: passes when
``dG_H_minus_dG_N2H >= 0``.

Stability
---------
Generally not the bottleneck because activity is so poor. Default
descriptor is bulk-Pourbaix at the cathodic operating point, but most
reasonable candidates pass.

Cost - open
-----------
NRR field is open: Mo, Fe, Ru, single-atom catalysts, MOFs.
No critical-mineral guard by default.

Foundational references
-----------------------
- Skúlason, E. et al. *Phys. Chem. Chem. Phys.* **14**, 1235 (2012).
  DOI: 10.1039/C1CP22271F.
- Suryanto, B. H. R. et al. *Nat. Catal.* **2**, 290 (2019).
  DOI: 10.1038/s41929-019-0252-4.
- Exner, K. S. *ACS Catal.* **12**, 13234 (2022).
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
        name="abs_U_L_minus_U_eq",
        units="V",
        scoring="lower_is_better_linear",
        params={"x_min": 0.0, "x_max": 1.5},
        direction="lower_better",
        description=(
            "|U_L − U_eq|: limiting-potential distance from the ideal floor. "
            "Best feasible candidates (Mo, Ru) have ≈ 0.5 V; worst-binders "
            "go up to ~1.5 V (range from Skúlason 2012 transition-metal "
            "screen). x_max=1.5 V matches that spread."
        ),
        references=("Skúlason, E. et al. PCCP 14, 1235 (2012), DOI 10.1039/C1CP22271F",),
    )

    her_suppression_guard = DescriptorSpec(
        name="dG_H_minus_dG_N2H",
        units="eV",
        scoring="binary_guard",
        params={
            "predicate": ">=",
            "threshold": 0.0,
            "passes_score": 1.0,
            "fails_score": 0.2,
        },
        direction="higher_better",
        description=(
            "HER-suppression guard: passes (1.0) when H is bound less "
            "favourably than N₂H (i.e. NRR not parasitised by HER); soft "
            "penalty 0.2 otherwise. Catch-all proxy - real NRR validation "
            "requires Ar-control experiments (Suryanto 2019)."
        ),
        references=("Suryanto, B. H. R. et al. Nat. Catal. 2, 290 (2019)",),
    )

    stability = bulk_pourbaix_descriptor(U_op_V_RHE=-0.3, pH_op=7.0, tau=0.05)

    return ReactionConfig(
        name="NRR",
        pathway=None,
        equilibrium_potential=0.092,
        operating_conditions={
            "U_op_V_RHE": -0.3,
            "pH_op": 7.0,
            "T_K": T_K_STANDARD,
        },
        pillars={
            "activity": PillarSpec(
                name="activity",
                descriptors=(activity,),
                guards=(her_suppression_guard,),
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
        # Activity is so hard for NRR that we weight it more heavily.
        default_weights=(0.50, 0.25, 0.25),
        description=(
            "NRR. Activity = |U_L−U_eq| with HER-suppression guard "
            "(ΔG_H − ΔG_N2H ≥ 0). Stability mild. **Field-known caveat: "
            "Ar-control protocols required for any experimental claim.**"
        ),
        references=(
            "Skúlason, E. et al. PCCP 14, 1235 (2012), DOI 10.1039/C1CP22271F",
            "Suryanto, B. H. R. et al. Nat. Catal. 2, 290 (2019)",
            "Exner, K. S. ACS Catal. 12, 13234 (2022)",
        ),
    )
