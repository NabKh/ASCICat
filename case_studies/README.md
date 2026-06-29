# ASCICat case studies

Four case studies demonstrating ASCICat's capabilities: **descriptor
flexibility, reaction tunability, and transferability across reactions
and material classes** - all with three genuine pillars (activity,
stability, cost).

## Overview

| # | Folder | Reaction | Activity | Stability | Cost | Rows |
|---|---|---|---|---|---|---|
| **CS1** | [`cs1_her_surface_energy/`](cs1_her_surface_energy/) | HER | `DFT_ads_E` - volcano (x★=−0.27, σ=0.15) | `surface_energy` γ - inverse linear | `Cost` - log | 361 |
| **CS2** | [`cs2_her_pourbaix/`](cs2_her_pourbaix/) | HER | `DFT_ads_E` - volcano (same as CS1) | `decomp_pH0_V0` + `decomp_pH0_Vneg05` - Pourbaix (min_worst) | `Cost` - log | 361 |
| **CS3** | [`cs3_co2rr_three_pathways/`](cs3_co2rr_three_pathways/) | CO2RR ×3 | `DFT_ads_E` - volcano (3 pathway-specific x★) | `surface_energy` γ - inverse linear | `Cost` - log | ~55k ×3 |
| **CS4** | [`cs4_oer_oxides_tran2024/`](cs4_oer_oxides_tran2024/) | OER | `eta_OER` - lower is better | `E_PBX` (Pourbaix) - lower is better | `cost_USD_per_kg` - log | 190 |

## What each case study demonstrates

| CS | Scientific point |
|---|---|
| CS1 | **Baseline** - 3-pillar ranking on DFT bimetallics; discovers Fe₂Sb₄ as top non-obvious candidate |
| CS2 | **Descriptor flexibility** - same 361 surfaces, swap γ → Pourbaix stability; ranking shifts from PGM-free (Fe₂Sb₄) to Pt-group (Cu₃Pt) |
| CS3 | **Reaction tunability** - three CO₂RR pathways (CO, CH₄, C₂H₄), three Sabatier optima, same framework |
| CS4 | **New reaction + material class** - OER on metal oxides with Pourbaix stability; validates PbO₂ as top OER anode |

## Three-pillar summary

| CS | Activity descriptor | Stability descriptor | Cost descriptor |
|---|---|---|---|
| CS1 | DFT adsorption energy (volcano) | Surface energy γ (J/m²) | Composition-weighted USGS price |
| CS2 | DFT adsorption energy (volcano) | Pourbaix decomposition energy (worst-case) | Composition-weighted USGS price |
| CS3 | DFT adsorption energy (pathway-specific volcano) | Surface energy γ (J/m²) | Composition-weighted USGS price |
| CS4 | OER overpotential η (V) | Bulk Pourbaix decomposition E_PBX (eV/atom) | Composition-weighted USGS price |

## Top hits

| CS | Top-1 hit | ASCI score |
|---|---|---|
| CS1 (γ stability) | Fe₂Sb₄ | 0.866 |
| CS2 (Pourbaix) | Cu₃Pt | 0.751 |
| CS3-CO | CdCu | 0.904 |
| CS3-CHO | CdCu | 0.902 |
| CS3-COCOH | CuZn | 0.910 |
| CS4 (OER oxides) | PbO₂ | 0.879 |

## How to run in the GUI

1. `ascicat gui`
2. **Tab 1** - Browse → load CSV
3. **Tab 1** - Load YAML → load config
4. **Tab 2** - Calculate ASCI
5. **Tab 3 / 4 / 5** - table / plots / sensitivity

| CS | Data CSV | YAML config |
|---|---|---|
| CS1 | `cs1_her_surface_energy/data/her_dataset.csv` | `cs1_her_surface_energy/cs1_her_gamma.yaml` |
| CS2 | `cs2_her_pourbaix/data/her_pourbaix_dataset.csv` | `cs2_her_pourbaix/cs2_her_pourbaix.yaml` |
| CS3-CO | `cs3_co2rr_three_pathways/data/co2rr_co_dataset.csv` | `cs3_co2rr_three_pathways/cs3_co2rr_co.yaml` |
| CS3-CHO | `cs3_co2rr_three_pathways/data/co2rr_cho_dataset.csv` | `cs3_co2rr_three_pathways/cs3_co2rr_cho.yaml` |
| CS3-COCOH | `cs3_co2rr_three_pathways/data/co2rr_cocoh_dataset.csv` | `cs3_co2rr_three_pathways/cs3_co2rr_cocoh.yaml` |
| CS4 | `cs4_oer_oxides_tran2024/data/oer_oxides_tran2024.csv` | `cs4_oer_oxides_tran2024/cs4_oer_oxides_tran2024.yaml` |

## Data sources

| CS | Source | Citation | License |
|---|---|---|---|
| CS1 | Oguz et al. 2025 | `oguz2025machine` | Published dataset used as-is |
| CS2 | Oguz et al. 2025 (activity + cost) + Materials Project (Pourbaix) | + Persson 2012 + Singh 2017 | Pourbaix data computed for this work using MP; CC-BY-4.0 (MP) |
| CS3 | OCx24 (`shuaibi2024open`) | arXiv:2411.11783 | CC-BY-4.0 |
| CS4 | Tran et al. 2024 SI Tables 1–8 + Dataverse | Nanoscale 16, 17090 (2024); DOI: 10.1039/D4NR01390E | CC-BY-4.0 (Dataverse) |
