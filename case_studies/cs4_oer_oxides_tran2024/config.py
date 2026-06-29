"""CS4 - OER on oxide catalysts (Tran et al. 2024, Nanoscale).

190 oxide materials screened through a multi-scale Pourbaix stability
funnel (bulk → surface → nanoscale) with OER overpotential and material
cost as additional filters.

Source:
    Tran, R. et al. "Rational design of nanoscale stabilized oxide
    catalysts for OER with OC22." Nanoscale 16, 17090-17101 (2024).
    DOI: 10.1039/D4NR01390E  |  arXiv: 2311.00784

Run as a script to dump the YAML the GUI can load::

    python config.py            # writes cs4_oer_oxides_tran2024.yaml
"""

from __future__ import annotations

from pathlib import Path

import yaml

from ascicat import DescriptorSpec, PillarSpec, ReactionConfig


def build_config() -> ReactionConfig:
    """Return the CS4 ReactionConfig for OER oxide screening."""

    activity = DescriptorSpec(
        name="eta_OER",
        units="V",
        scoring="lower_is_better_linear",
        params={"x_min": 0.18, "x_max": 0.80},
        direction="lower_better",
        description=(
            "Theoretical OER overpotential η (V) from GNN-predicted OH* "
            "and O* adsorption energies on all Wulff-shape facets. OOH* "
            "estimated via the universal scaling relation ΔG_OOH = ΔG_OH "
            "+ 3.26 eV. Lower η = more active catalyst. Linear "
            "normalisation on [0.18, 0.80] V matches the dataset range."
        ),
        references=(
            "Tran, R. et al. Nanoscale 16, 17090 (2024)",
            "Man, I. C. et al. ChemCatChem 3, 1159 (2011)",
            "Rossmeisl, J. et al. J. Electroanal. Chem. 607, 83 (2007)",
        ),
    )

    stability = DescriptorSpec(
        name="E_PBX",
        units="eV/atom",
        scoring="lower_is_better_linear",
        params={"x_min": 0.0, "x_max": 0.80},
        direction="lower_better",
        description=(
            "Bulk Pourbaix decomposition energy at OER conditions "
            "(U = 1.23 V vs RHE, pH = 0). E_PBX = 0 means the material "
            "sits on the Pourbaix hull (thermodynamically stable). "
            "Materials with E_PBX ≤ 0.50 eV are bulk-stable; those with "
            "0.50 < E_PBX ≤ 0.80 eV can be nanoscale-stabilized via "
            "surface energy contributions (Wulff nanoparticle formation "
            "energy framework). Linear normalisation on [0.0, 0.80] eV."
        ),
        references=(
            "Tran, R. et al. Nanoscale 16, 17090 (2024)",
            "Persson, K. A. et al. Phys. Rev. B 85, 235438 (2012)",
            "Singh, A. K. et al. Chem. Mater. 29, 10159 (2017)",
        ),
    )

    cost = DescriptorSpec(
        name="cost_USD_per_kg",
        units="USD/kg",
        scoring="lower_is_better_log",
        params={"x_min": 0.5, "x_max": 200_000.0},
        direction="lower_better",
        description=(
            "Composition-weighted material cost (elemental prices, "
            "atomic-fraction averaging). Log-normalised on "
            "[$0.5, $200 000]/kg. Tran et al. used this as an explicit "
            "screening filter alongside activity and stability."
        ),
        references=(
            "Tran, R. et al. Nanoscale 16, 17090 (2024)",
            "USGS Mineral Commodity Summaries 2025",
            "Vesborg & Jaramillo, RSC Adv. 2, 7933 (2012)",
        ),
    )

    return ReactionConfig(
        name="OER",
        pathway="acid",
        equilibrium_potential=1.23,
        operating_conditions={
            "U_op_V_RHE": 1.23,
            "pH_op": 0.0,
            "T_K": 298.15,
        },
        pillars={
            "activity":  PillarSpec(name="activity",  descriptors=(activity,)),
            "stability": PillarSpec(name="stability", descriptors=(stability,)),
            "cost":      PillarSpec(name="cost",      descriptors=(cost,)),
        },
        default_weights=(1 / 3, 1 / 3, 1 / 3),
        description=(
            "CS4 - OER acidic on oxide catalysts (Tran et al. 2024, "
            "190 candidates from OC22 multi-scale screening). "
            "Demonstrates ASCICat on a new reaction (OER) and material "
            "class (oxides) with Pourbaix stability as the stability "
            "descriptor."
        ),
        references=(
            "Tran, R. et al. Nanoscale 16, 17090 (2024)",
            "Man, I. C. et al. ChemCatChem 3, 1159 (2011)",
            "Persson, K. A. et al. Phys. Rev. B 85, 235438 (2012)",
        ),
    )


if __name__ == "__main__":
    cfg = build_config()
    out = Path(__file__).with_name("cs4_oer_oxides_tran2024.yaml")
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
    print(f"wrote {out}")
