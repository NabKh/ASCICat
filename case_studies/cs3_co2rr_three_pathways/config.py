"""CS3 - CO2RR three pathways (CO, CHO, COCOH) on OCx24 surfaces.

Data: the 55,913 binary surfaces of the Open Catalyst Experiments 2024
computed dataset (Abed et al. 2024, comp_df_241022.csv) that carry a
cleavage energy. Adsorption energies (VASP, RPBE; AdsorbML pipeline) and the
cleavage energy (column ``surface_energy``) are taken unchanged from OCx24;
``Cost`` is computed by ``case_studies/prepare_inputs.py`` (mass-fraction
weighting, bundled USGS MCS 2025 prices).

Activity apexes (electronic adsorption energies, gas-phase references of
OCx24):

- CO pathway: -0.67 eV on *CO, the optimum of the CO-reduction volcano of
  Liu et al. (2017), converted to RPBE electronic energy by Tran & Ulissi
  (2018) and used by OCx24 to select C2+ candidates. It describes the CO
  binding suited to the further reduction of CO, not the release of CO as a
  product.
- CHO and COCOH pathways: no published optimum exists on this energy scale.
  The apex is anchored on copper, the reference catalyst for CH4 and C2
  products: the median of the OCx24 minimum adsorption energy over the nine
  facets of fcc Cu (mp-30) in the same dataset, -0.22 eV (*CHO) and
  -0.42 eV (*COCOH). For comparison the fcc-Cu median for *CO is -0.70 eV,
  close to the published CO optimum.

σ = 0.15 eV for all three is a design choice.

Run as a script to dump three YAMLs the GUI can load::

    python config.py        # writes cs3_co_dataset.yaml, cs3_cho_dataset.yaml, cs3_cocoh_dataset.yaml
"""

from __future__ import annotations

from pathlib import Path

import yaml

from ascicat import DescriptorSpec, PillarSpec, ReactionConfig
from ascicat.reactions._common import surface_energy_descriptor


# Pathway-specific apexes on OCx24 electronic adsorption energies (see the
# module docstring for their provenance). Equilibrium potentials vs RHE from
# Nitopi et al. (2019), Table 2; they are metadata and enter no score.
OCX24_REF = "Abed, J. et al. arXiv:2411.11783 (2024), OCx24, doi:10.48550/arXiv.2411.11783"
PATHWAYS = {
    "CO": {
        "x_star": -0.67,
        "label": "CO2RR via *CO (CO binding of the CO-reduction volcano)",
        "equilibrium_potential": -0.10,
        "apex_note": "Optimum of the CO-reduction volcano of Liu et al. (2017), converted to RPBE electronic energy by Tran & Ulissi (2018) and used by OCx24 to select C2+ candidates; it describes the CO binding suited to the further reduction of CO, not the release of CO as a product",
        "apex_refs": (
            "Liu, X. et al. Nat. Commun. 8, 15438 (2017), doi:10.1038/ncomms15438",
            "Tran, K. & Ulissi, Z. W. Nat. Catal. 1, 696 (2018), doi:10.1038/s41929-018-0142-1",
        ),
    },
    "CHO": {
        "x_star": -0.22,
        "label": "CO2RR-CHO (8e⁻ - CH₄ via formyl intermediate)",
        "equilibrium_potential": 0.17,
        "apex_note": "median *CHO energy over the facets of fcc Cu (mp-30) in OCx24 (design rule)",
        "apex_refs": (),
    },
    "COCOH": {
        "x_star": -0.42,
        "label": "CO2RR-C₂ (12e⁻ - C₂H₄/C₂H₅OH via C–C coupling)",
        "equilibrium_potential": 0.08,
        "apex_note": "median *COCOH energy over the facets of fcc Cu (mp-30) in OCx24 (design rule)",
        "apex_refs": (),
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
            f"CO2RR via *{pathway}: electronic adsorption energy from OCx24 "
            f"(VASP, RPBE). Apex {spec['x_star']:+.2f} eV: {spec['apex_note']}; "
            "σ = 0.15 eV (design choice)."
        ),
        references=(OCX24_REF,) + spec["apex_refs"],
    )

    stability = surface_energy_descriptor(x_min=0.1, x_max=5.0)
    stability = DescriptorSpec(
        name=stability.name,
        units=stability.units,
        scoring=stability.scoring,
        params=dict(stability.params),
        direction=stability.direction,
        description=(
            "OCx24 cleavage energy of the surface (column surface_energy), "
            "lower scores higher on [0.1, 5.0] (design choice). A proxy for "
            "facet stability, not for electrochemical stability."
        ),
        references=(OCX24_REF,),
    )

    cost = DescriptorSpec(
        name="Cost",
        units="USD/kg",
        scoring="lower_is_better_log",
        params={"x_min": 0.5, "x_max": 200_000.0},
        direction="lower_better",
        description=(
            "Material cost in USD per kg: mass-fraction-weighted element "
            "prices (bundled USGS MCS 2025 snapshot) for the material "
            "composition (OCx24 slab_comp); log-normalised on [$0.5, $200 000]/kg (design choice)."
        ),
        references=("USGS Mineral Commodity Summaries 2025, doi:10.3133/mcs2025",),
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
            OCX24_REF,
            "Nitopi, S. et al. Chem. Rev. 119, 7610 (2019), doi:10.1021/acs.chemrev.8b00705",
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
