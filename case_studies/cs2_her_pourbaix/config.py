"""CS2 - HER with bulk-Pourbaix stability (multi-descriptor, worst-case).

Same 361 candidates as CS1; the stability descriptor swap is the
descriptor-flexibility demonstration. Two stability descriptors,
aggregated with ``min_worst`` so the score reflects the **worst-case**
Pourbaix-stability across the operating-potential window:

- ``decomp_pH0_V0``      - bulk Pourbaix at U=0 V vs RHE, pH=0
                           (HER equilibrium potential)
- ``decomp_pH0_Vneg05``  - bulk Pourbaix at U=−0.5 V vs RHE, pH=0
                           (cathodic-overpotential excursion)

This captures the practical concern that PEM-HER cathodes operate at
U ∈ [−0.2, 0] V during steady-state but can transient excursions during
start-up / shut-down. ``min_worst`` aggregation means a candidate is
only "stable" if it survives **both** conditions.

Run as a script to dump the YAML the GUI can load::

    python config.py            # writes cs2_her_pourbaix.yaml next to this file
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import yaml

from ascicat import PillarSpec
from ascicat.reactions._common import bulk_pourbaix_descriptor

# Reuse CS1's config so the activity + cost pillars are identical.
sys.path.insert(0, str(Path(__file__).parent.parent / "cs1_her_surface_energy"))
from config import build_config as build_cs1  # noqa: E402


def build_config():
    """CS2 = CS1 with stability swapped to two-descriptor worst-case Pourbaix."""
    cs1 = build_cs1()

    pourbaix_eq = bulk_pourbaix_descriptor(
        U_op_V_RHE=0.0,
        pH_op=0.0,
        column="decomp_pH0_V0",
        tau=0.05,
    )

    pourbaix_cathodic = bulk_pourbaix_descriptor(
        U_op_V_RHE=-0.5,
        pH_op=0.0,
        column="decomp_pH0_Vneg05",
        tau=0.05,
    )

    stability = PillarSpec(
        name="stability",
        descriptors=(pourbaix_eq, pourbaix_cathodic),
        aggregator="min_worst",
        aggregator_weights=(0.5, 0.5),
    )

    cs2 = cs1.with_pillar("stability", stability)

    return replace(
        cs2,
        pathway="acid_RPBE_dE_pourbaix_worstcase",
        description=(
            "CS2 - HER acidic, ΔE_H activity (RPBE) + worst-case bulk-Pourbaix "
            "stability at U = 0 and -0.5 V vs RHE, pH 0 (computed for this "
            "work from Materials Project entries; soft-step τ = 0.05 eV/atom, "
            "design choice). "
            "Same 361 candidates as CS1; multi-descriptor stability pillar "
            "demonstrates the package's `min_worst` aggregator."
        ),
        references=tuple(cs1.references) + (
            "Persson, K. A. et al. Phys. Rev. B 85, 235438 (2012)",
            "Singh, A. K. et al. Chem. Mater. 29, 10159 (2017)",
            "Patel, A. M. et al. Phys. Chem. Chem. Phys. 21, 25323 (2019)",
        ),
    )


if __name__ == "__main__":
    cfg = build_config()
    out = Path(__file__).with_name("cs2_her_pourbaix.yaml")
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
    print(f"wrote {out}")
