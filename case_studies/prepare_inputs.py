"""Regenerate the derived input columns of the case studies.

Run from the repository root::

    python case_studies/prepare_inputs.py

What it does
------------
1. HER case studies (CS1, CS2): keeps the published cost of Oguz et al. (2025)
   as ``Cost_Oguz2025`` (atom-fraction-weighted spot prices of 22 April 2025)
   and writes ``Cost`` = mass-fraction-weighted price of the composition in
   ``symbol`` from the bundled USGS MCS 2025 price table.
2. CO2RR case study (CS3): writes ``Cost`` the same way from the material
   composition in ``slab_comp`` (OCx24 ``Element-fraction`` notation).

Adsorption energies, surface or cleavage energies and Pourbaix energies are
never modified. The script is idempotent.

The copper anchors of the CS3 CHO and COCOH apexes are documented by
``cu_anchor()``, which needs the OCx24 computed table comp_df_241022.csv
(733 MB, https://dl.fbaipublicfiles.com/opencatalystproject/data/ocx24/comp_df_241022.csv,
md5 9e75b95bb1a2ae691f07cf630eac3378); it is not run by default.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ascicat.prices import composition_price, get_price_table  # noqa: E402

PRICES = get_price_table()


def _mass_cost(formulas: pd.Series) -> list[float]:
    cache: dict[str, float] = {}
    out = []
    for f in formulas.astype(str):
        if f not in cache:
            cache[f] = composition_price(f, PRICES, basis="mass")
        out.append(cache[f])
    return out


def prepare_her(csv: Path) -> None:
    df = pd.read_csv(csv)
    if "Cost_Oguz2025" not in df.columns:
        df["Cost_Oguz2025"] = df["Cost"]
    df["Cost"] = _mass_cost(df["symbol"])
    if df["Cost"].isna().any():
        raise ValueError(f"{csv}: unpriced compositions {df.loc[df.Cost.isna(), 'symbol'].unique()}")
    df.to_csv(csv, index=False)
    print(f"{csv.relative_to(HERE)}: Cost recomputed for {len(df)} rows")


def prepare_co2rr(csv: Path) -> None:
    df = pd.read_csv(csv)
    df["Cost"] = _mass_cost(df["slab_comp"])
    if df["Cost"].isna().any():
        raise ValueError(f"{csv}: unpriced compositions")
    df.to_csv(csv, index=False)
    print(f"{csv.relative_to(HERE)}: Cost recomputed for {len(df)} rows")


def cu_anchor(comp_df_csv: str) -> dict[str, float]:
    """Median OCx24 adsorption energies over the facets of fcc Cu (mp-30)."""
    cols = ["bulk_id", "CO_min_sp_e", "CHO_min_sp_e", "COCOH_min_sp_e"]
    ocx = pd.read_csv(comp_df_csv, usecols=cols)
    cu = ocx[ocx.bulk_id == "mp-30"]
    return cu[cols[1:]].median().round(2).to_dict()


if __name__ == "__main__":
    prepare_her(HERE / "cs1_her_surface_energy/data/her_dataset.csv")
    prepare_her(HERE / "cs2_her_pourbaix/data/her_pourbaix_dataset.csv")
    for p in ("co", "cho", "cocoh"):
        prepare_co2rr(HERE / f"cs3_co2rr_three_pathways/data/co2rr_{p}_dataset.csv")
