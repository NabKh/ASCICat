"""CS1 - HER with surface-energy stability.

Builds the :class:`~ascicat.spec.ReactionConfig` for the HER case study on
the 361 bimetallic surfaces of Oguz et al. (2025): electronic H adsorption
energy ΔE_H (VASP, RPBE) as activity, surface energy γ as stability, and
mass-fraction-weighted material cost from the bundled price table.

Run as a script to dump the YAML the GUI can load::

    python config.py            # writes cs1_her_gamma.yaml next to this file
"""

from __future__ import annotations

from pathlib import Path

import yaml

from ascicat import DescriptorSpec, PillarSpec, ReactionConfig
from ascicat.reactions._common import surface_energy_descriptor


def build_config() -> ReactionConfig:
    """Return the CS1 ReactionConfig.

    Activity points at ``DFT_ads_E`` (ΔE_H from Oguz et al. 2025).
    Stability uses the package's ``surface_energy_descriptor`` template
    against the ``surface_energy`` column of the same dataset.
    Cost points at ``Cost``, recomputed by ``case_studies/prepare_inputs.py``
    with mass-fraction weighting and the bundled USGS MCS 2025 prices. The
    published cost of Oguz et al. (atom-fraction-weighted spot prices of
    22 April 2025) is kept in ``Cost_Oguz2025`` for comparison.
    """
    activity = DescriptorSpec(
        name="DFT_ads_E",
        units="eV",
        scoring="volcano_linear",
        params={"x_star": -0.27, "sigma": 0.15},
        direction="volcano",
        description=(
            "Electronic H adsorption energy ΔE_H on bimetallic surfaces "
            "(VASP, RPBE). Apex -0.27 eV, i.e. ΔG_H ≈ -0.03 eV with the "
            "+0.24 eV correction of Nørskov et al. (2005), as adopted by "
            "Tran & Ulissi (2018) and Oguz et al. (2025); σ = 0.15 eV is "
            "half the width of the Oguz et al. HER window."
        ),
        references=(
            "Nørskov, J. K. et al. J. Electrochem. Soc. 152, J23 (2005), doi:10.1149/1.1856988",
            "Tran, K. & Ulissi, Z. W. Nat. Catal. 1, 696 (2018), doi:10.1038/s41929-018-0142-1",
            "Oguz, I. C. et al. ACS Catal. 15, 19461 (2025), doi:10.1021/acscatal.5c04967",
        ),
    )

    stability = surface_energy_descriptor(x_min=0.1, x_max=5.0)

    cost = DescriptorSpec(
        name="Cost",
        units="USD/kg",
        scoring="lower_is_better_log",
        params={"x_min": 0.5, "x_max": 200_000.0},
        direction="lower_better",
        description=(
            "Material cost in USD per kg of material: mass-fraction-weighted "
            "element prices (bundled USGS MCS 2025 snapshot, 2024 estimates). "
            "Log-normalised on [$0.5, $200 000]/kg (design choice)."
        ),
        references=(
            "USGS Mineral Commodity Summaries 2025, doi:10.3133/mcs2025",
        ),
    )

    return ReactionConfig(
        name="HER",
        pathway="acid_RPBE_dE_gamma",
        equilibrium_potential=0.0,
        operating_conditions={"U_op_V_RHE": 0.0, "pH_op": 0.0, "T_K": 298.15},
        pillars={
            "activity":  PillarSpec(name="activity",  descriptors=(activity,)),
            "stability": PillarSpec(name="stability", descriptors=(stability,)),
            "cost":      PillarSpec(name="cost",      descriptors=(cost,)),
        },
        default_weights=(1 / 3, 1 / 3, 1 / 3),
        description=(
            "CS1 - HER acidic on the Oguz et al. (2025) bimetallics, ΔE_H "
            "activity (RPBE), surface-energy stability, mass-weighted cost. "
            "Same data as Oguz et al.; scoring windows are ASCICat's, so "
            "scores differ from the published index."
        ),
        references=(
            "Oguz, I. C. et al. ACS Catal. 15, 19461 (2025), doi:10.1021/acscatal.5c04967",
        ),
    )


if __name__ == "__main__":
    cfg = build_config()
    out = Path(__file__).with_name("cs1_her_gamma.yaml")
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
    print(f"wrote {out}")
