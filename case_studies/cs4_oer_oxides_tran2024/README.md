# CS4 - OER on oxide catalysts (Tran et al. 2024)

## Scope

Demonstrates ASCICat on the **oxygen evolution reaction (OER)** using
oxide catalyst candidates screened from the OC22 dataset. This is the
first non-HER/CO2RR case study in the package, adding a new reaction
and a new material class (metal oxides) to the portfolio.

## Data source

**Paper:**
Tran, R.; Huang, L.; Zi, Y.; Wang, S.; Comer, B. M.; Wu, X.;
Raaijman, S. J.; Sinha, N. K.; Sadasivan, S.; Thundiyil, S.;
Mamtani, K. B.; Iyer, G.; Grabow, L.; Lu, L.; Chen, J.
"Rational design of nanoscale stabilized oxide catalysts for OER
with OC22."
*Nanoscale* **16**, 17090--17101 (2024).

- **DOI:** [10.1039/D4NR01390E](https://doi.org/10.1039/D4NR01390E)
- **arXiv:** [2311.00784](https://arxiv.org/abs/2311.00784) (open access)
- **Data repository:** [University of Houston Dataverse](https://dataverse.tdl.org/dataset.xhtml?persistentId=doi:10.18738/T8/APJFTM)
  (4,119 JSON files, one per oxide material - raw DFT energies and
  relaxed structures under CC-BY-4.0 license)
- **Supplementary material (tables used here):**
  [RSC SI PDF](https://www.rsc.org/suppdata/d4/nr/d4nr01390e/d4nr01390e1.pdf)

## Screening methodology (from the paper)

Tran et al. screened **4,119 oxide materials** from OC22 through a
multi-scale stability funnel:

1. **Bulk Pourbaix stability** - Pourbaix decomposition energy E_PBX
   at OER conditions (U = 1.23 V vs RHE, pH = 0)
2. **Surface Pourbaix stability** - surface energy under
   electrochemical potential (pH, U dependent)
3. **Nanoscale Pourbaix stability** - Wulff nanoparticle formation
   energy incorporating surface contributions
4. **OER overpotential** - from GNN-predicted OH\* and O\* adsorption
   energies on all Wulff-shape facets; OOH\* via the universal scaling
   relation (ΔG\_OOH = ΔG\_OH + 3.26 eV)
5. **Metastability** - energy above the convex hull (E\_hull)
6. **Material cost** - composition-weighted elemental prices

**190 candidates** passed all screening criteria (Tables 1--7 of the SI).
Of these, 122 are bulk-stable (E\_PBX ≤ 0.50 eV), 38 are
nanoscale-stabilized (0.50 < E\_PBX ≤ 0.80 eV), and 30 have
E\_PBX > 0.80 eV (highly metastable).

## Data in this case study

The CSV `data/oer_oxides_tran2024.csv` contains **190 candidate oxides**
transcribed from SI Tables 1--8, with the following columns:

| Column | Pillar | Description |
|---|---|---|
| `formula` | - | Oxide composition (e.g., PbO2, Co(BiO3)2) |
| `space_group` | - | Crystal space group |
| `n_facets` | - | Number of facets on the Wulff shape |
| `eta_OER` | **Activity** | OER overpotential η (V) - lower = more active |
| `E_PBX` | **Stability** | Bulk Pourbaix decomposition energy (eV/atom) - lower = more stable |
| `E_hull` | (info) | Energy above convex hull (eV/atom) - metastability. **Not scored**; 3 Cmmm ruthenate rows are left blank (their source values were impossible negatives, awaiting re-transcription from the SI). |
| `cost_USD_per_kg` | **Cost** | Composition-weighted material cost (USD/kg), **as reported in Tran et al. (2024)** - external input data that ASCICat *scores*, not a value recomputed by ASCICat's bundled price engine (which does not cover every element here, e.g. Hg/Se/Tl). |

## ASCICat configuration

```yaml
Reaction:    OER
Pathway:     acid
U_eq:        1.23 V vs RHE

Activity:    eta_OER   → lower_is_better_linear [0.18, 0.80] V
Stability:   E_PBX     → lower_is_better_linear [0.00, 0.80] eV/atom
Cost:        cost_USD_per_kg → lower_is_better_log [0.5, 200000] $/kg

Weights:     1/3, 1/3, 1/3 (equal)
```

## How to run

### In the GUI
1. `ascicat gui`
2. Load data: `case_studies/cs4_oer_oxides_tran2024/data/oer_oxides_tran2024.csv`
3. Load config: `case_studies/cs4_oer_oxides_tran2024/cs4_oer_oxides_tran2024.yaml`
4. Calculate ASCI → view plots

### From Python
```python
from ascicat import ASCICalculator, ReactionConfig
import pandas as pd, yaml

with open("case_studies/cs4_oer_oxides_tran2024/cs4_oer_oxides_tran2024.yaml") as f:
    cfg = ReactionConfig.from_dict(yaml.safe_load(f))

df = pd.read_csv("case_studies/cs4_oer_oxides_tran2024/data/oer_oxides_tran2024.csv")
calc = ASCICalculator(cfg)
ranked = calc.rank(df)
print(ranked.nlargest(10, "ASCI_score")[["formula", "ASCI_score", "eta_OER", "E_PBX", "cost_USD_per_kg"]])
```

## Expected top performers

| Rank | Formula | ASCI | η (V) | E\_PBX (eV) | Cost ($/kg) |
|------|---------|------|-------|------------|-------------|
| 1 | PbO2 | 0.879 | 0.33 | 0.00 | 2.41 |
| 2 | HgSeO4 | 0.874 | 0.18 | 0.00 | 65.47 |
| 3 | Bi4O7 | 0.863 | 0.22 | 0.04 | 22.67 |
| 4 | Na2Se2O7 | 0.844 | 0.21 | 0.00 | 110.43 |
| 5 | Cd2PbO4 | 0.815 | 0.22 | 0.29 | 2.59 |

PbO2 is a known industrial OER anode material (lead-acid batteries,
electrowinning). **Important framing:** the 190 candidates here are Tran et
al.'s *pre-screened survivors* of 4,119 oxides (PbO2 was already among their
top hits), and PbO2 leads a *tight* cluster (HgSeO4 0.874, Bi4O7 0.863 - within
~0.016 ASCI). So this is a **consistency check**, not a blind prediction:
ASCICat independently re-ranks a pre-filtered list and recovers a known
industrial anode at the top. It shows the framework reproduces accepted
chemistry; on its own it is *not* predictive validation.

## What this case study demonstrates

- **New reaction** - OER, distinct from HER (CS1–CS2) and CO2RR (CS3)
- **New material class** - metal oxides instead of metallic alloys
- **Pourbaix stability** - bulk Pourbaix decomposition as stability
  descriptor (different from surface energy in CS1)
- **Published open data** - fully traceable to a peer-reviewed 2024
  paper with data deposited in a public repository

## How to download the full raw dataset

The complete OC22-derived database is available from the University of
Houston Dataverse:

```
https://dataverse.tdl.org/dataset.xhtml?persistentId=doi:10.18738/T8/APJFTM
```

The repository contains `set0.tar.gz`, `set1.tar.gz`, etc. - tar
archives that together hold **4,119 JSON files** (one per oxide
material, named by Materials Project ID, e.g., `mp-775737.json`).
Each JSON file contains a list of dictionary objects, one per
surface/facet, with:

- Bulk metadata (formula, space group, DFT bulk energy, composition)
- A `slabs` dictionary with all **bare slabs** (`slab-` prefix) and
  **adsorbate slabs** (`adslab-` prefix) for OH\*, O\*, OOH\*
- Relaxed/unrelaxed energies, atomic positions, lattice parameters,
  surface properties, and adsorption energies

This is the **raw computational database** for all 4,119 oxides - not
just the 190 screened candidates. The 190 candidates in our CSV were
obtained by applying the multi-scale screening funnel described in the
paper and are tabulated in SI Tables 1--8. See SI Section "Database
usage" (p. 11) for the full JSON schema.

## References

1. Tran, R. et al. *Nanoscale* **16**, 17090 (2024).
   DOI: [10.1039/D4NR01390E](https://doi.org/10.1039/D4NR01390E)
2. Man, I. C. et al. *ChemCatChem* **3**, 1159 (2011) - OER universal
   scaling relations.
3. Persson, K. A. et al. *Phys. Rev. B* **85**, 235438 (2012) -
   Pourbaix decomposition methodology.
4. Singh, A. K. et al. *Chem. Mater.* **29**, 10159 (2017) -
   electrochemical stability of metastable materials.
5. Tran, R. et al. *ACS Catal.* **13**, 3066 (2023) - OC22 dataset.
6. Rossmeisl, J. et al. *J. Electroanal. Chem.* **607**, 83 (2007) -
   OER thermodynamics.

## License

The screening results (SI Tables 1--7) are published under RSC's
standard terms. The raw database on Dataverse is CC-BY-4.0.
