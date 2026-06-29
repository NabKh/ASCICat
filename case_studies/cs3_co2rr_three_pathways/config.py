"""CS3 - CO2RR three pathways (CO, CHO, COCOH).

Three configs with three pathway-specific Sabatier optima. All share
the same stability (γ) and cost pillars; only the active-column
``DescriptorSpec`` and ``x_star`` differ.

Run as a script to dump three YAMLs the GUI can load::

    python config.py        # writes cs3_co_dataset.yaml, cs3_cho_dataset.yaml, cs3_cocoh_dataset.yaml
"""

from __future__ import annotations

from pathlib import Path

import yaml

from ascicat import DescriptorSpec, PillarSpec, ReactionConfig
from ascicat.reactions._common import surface_energy_descriptor


# Pathway-specific Sabatier optima (Peterson-Nørskov 2010):
PATHWAYS = {
    "CO": {
        "x_star": -0.67,
        "label": "CO2RR-CO (2e⁻ - CO production)",
        "equilibrium_potential": -0.11,
    },
    "CHO": {
        "x_star": -0.48,
        "label": "CO2RR-CHO (8e⁻ - CH₄ via formyl intermediate)",
        "equilibrium_potential": 0.17,
    },
    "COCOH": {
        "x_star": -0.32,
        "label": "CO2RR-C₂ (12e⁻ - C₂H₄/C₂H₅OH via C–C coupling)",
        "equilibrium_potential": 0.08,
    },
}


def build_config(pathway: str) -> ReactionConfig:
    if pathway not in PATHWAYS:
        raise KeyError(f"unknown pathway {pathway!r}; choose from {list(PATHWAYS)}")
    spec = PATHWAYS[pathway]

    activity = DescriptorSpec(
        name="DFT_ads_E",   # primary intermediate energy in each pathway CSV
        units="eV",
        scoring="volcano_linear",
        params={"x_star": spec["x_star"], "sigma": 0.15},
        direction="volcano",
        description=(
            f"CO2RR via *{pathway}: ΔE adsorption energy of the "
            f"rate-determining intermediate (BEEF-vdW). Sabatier apex at "
            f"{spec['x_star']:+.2f} eV per Peterson-Nørskov 2010."
        ),
        references=(
            "Peterson, A. A. & Nørskov, J. K. J. Phys. Chem. Lett. 1, 3192 (2010)",
            "Shuaibi, M. et al. (2024) - OCx24 dataset (DFT calculations)",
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
            "Composition-weighted material cost (USGS MCS 2024 element prices; "
            "pre-computed in the OCx24-derived dataset)."
        ),
        references=(
            "USGS Mineral Commodity Summaries 2024",
            "Vesborg & Jaramillo, RSC Adv. 2, 7933 (2012)",
        ),
    )

    return ReactionConfig(
        name="CO2RR",
        pathway=pathway,
        equilibrium_potential=spec["equilibrium_potential"],
        operating_conditions={"U_op_V_RHE": -0.5, "pH_op": 7.0, "T_K": 298.15},
        pillars={
            "activity":  PillarSpec(name="activity",  descriptors=(activity,)),
            "stability": PillarSpec(name="stability", descriptors=(stability,)),
            "cost":      PillarSpec(name="cost",      descriptors=(cost,)),
        },
        default_weights=(1 / 3, 1 / 3, 1 / 3),
        description=spec["label"],
        references=(
            "Peterson, A. A. & Nørskov, J. K. J. Phys. Chem. Lett. 1, 3192 (2010)",
            "Shuaibi, M. et al. (2024) - OCx24 dataset",
        ),
    )


if __name__ == "__main__":
    out_dir = Path(__file__).parent
    for pathway in PATHWAYS:
        cfg = build_config(pathway)
        out = out_dir / f"cs3_co2rr_{pathway.lower()}.yaml"
        with out.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
        print(f"wrote {out}")
