"""CS1 - HER with surface-energy stability.

Builds the :class:`~ascicat.spec.ReactionConfig` for the HER baseline
(Oguz 2025 dataset, BEEF-vdW ΔE convention, γ stability,
composition-weighted USGS cost).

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

    Activity points at ``DFT_ads_E`` (the user's column, untouched).
    Stability uses the package's ``surface_energy_descriptor`` template
    against the user's ``surface_energy`` column.
    Cost points at ``Cost`` (already composition-weighted USGS in the
    user's CSV; package's auto-enrichment is opt-in elsewhere).
    """
    activity = DescriptorSpec(
        name="DFT_ads_E",
        units="eV",
        scoring="volcano_linear",
        params={"x_star": -0.27, "sigma": 0.15},
        direction="volcano",
        description=(
            "DFT H-adsorption energy on bimetallic surfaces "
            "(GPAW + BEEF-vdW, ΔE convention). Sabatier optimum at -0.27 eV; "
            "σ = 0.15 eV tolerance per Greeley-Nørskov 2006 PNAS."
        ),
        references=(
            "Greeley, J. et al. Nat. Mater. 5, 909 (2006)",
            "Nørskov, J. K. et al. J. Electrochem. Soc. 152, J23 (2005)",
            "Oguz, I. C. et al. (2025) - bimetallic HER dataset",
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
            "Composition-weighted material cost (USGS MCS 2024 element prices, "
            "atomic-fraction averaging - pre-computed in the Oguz 2025 dataset). "
            "Log-normalised on [$0.5, $200 000]/kg."
        ),
        references=(
            "USGS Mineral Commodity Summaries 2024",
            "Vesborg & Jaramillo, RSC Adv. 2, 7933 (2012)",
        ),
    )

    return ReactionConfig(
        name="HER",
        pathway="acid_BEEFvdW_gamma",
        equilibrium_potential=0.0,
        operating_conditions={"U_op_V_RHE": 0.0, "pH_op": 0.0, "T_K": 298.15},
        pillars={
            "activity":  PillarSpec(name="activity",  descriptors=(activity,)),
            "stability": PillarSpec(name="stability", descriptors=(stability,)),
            "cost":      PillarSpec(name="cost",      descriptors=(cost,)),
        },
        default_weights=(1 / 3, 1 / 3, 1 / 3),
        description=(
            "CS1 - HER acidic, BEEF-vdW ΔE convention. "
            "Baseline reproducing Oguz 2025 ranking."
        ),
        references=(
            "Greeley, J. et al. Nat. Mater. 5, 909 (2006)",
            "Oguz, I. C. et al. (2025)",
        ),
    )


if __name__ == "__main__":
    cfg = build_config()
    out = Path(__file__).with_name("cs1_her_gamma.yaml")
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
    print(f"wrote {out}")
