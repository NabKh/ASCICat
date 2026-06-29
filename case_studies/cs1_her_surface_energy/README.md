# CS1 - HER with surface-energy stability

## Scope

3-pillar HER ranking on DFT bimetallic surfaces. Demonstrates the
baseline ASCICat workflow: load data, apply config, rank candidates.

## Data

- **File**: `data/her_dataset.csv`
- **Rows**: 361
- **Source**: Oguz et al. (2025) - bimetallic HER dataset.
- **DFT level**: GPAW + BEEF-vdW, ΔE convention (no ZPE+TS correction).
- **Composition space**: bimetallics from {Cu, Sb, Sn, Ni, Co, Fe, Mn,
  Mo, Nb, Ti}, ratios (3:1, 2:1, 1:1, 1:2, 1:3).
- **Facets**: low-index (111, 100, 110) for fcc/hcp.

## Descriptors

| Column | Pillar | Role |
|---|---|---|
| `DFT_ads_E` | Activity | ΔE_H, BEEF-vdW - volcano scoring (x★=−0.27 eV, σ=0.15 eV) |
| `surface_energy` | Stability | γ in J/m² - inverse linear scoring |
| `Cost` | Cost | Composition-weighted USGS price - log-normalised on [$0.5, $200k]/kg |

## Configuration

See `cs1_her_gamma.yaml` for the full YAML config, or `config.py` to
build it programmatically.

## How to run

### GUI
1. `ascicat gui`
2. Load data: `data/her_dataset.csv`
3. Load config: `cs1_her_gamma.yaml`
4. Calculate ASCI → view ranked table and plots

### Python
```python
from ascicat import ASCICalculator, ReactionConfig
import pandas as pd, yaml

with open("cs1_her_gamma.yaml") as f:
    cfg = ReactionConfig.from_dict(yaml.safe_load(f))

df = pd.read_csv("data/her_dataset.csv")
ranked = ASCICalculator(cfg).rank(df)
print(ranked.nlargest(5, "ASCI_score")[["symbol", "ASCI_score", "rank"]])
```

## Expected top performers

| Rank | Hit | ASCI score |
|------|-----|------------|
| 1 | Fe₂Sb₄ | 0.865 |
| 2 | Cu₆Sb₂ | 0.863 |
| 3 | Fe₂Sb₄ (second facet) | 0.861 |
| 4 | Cu₃Sb | 0.851 |
| 5 | Cu₆Sn₂ | 0.850 |

(Values from a clean run of the shipped data + config; the dataset contains
multiple surface entries per composition, so Fe₂Sb₄ appears at more than one
rank. No candidate reaches 0.89.)

The dataset is **bimetallic - it contains no pure Pt**. Pt-containing alloys
span ASCI ≈ 0.32–0.60 (e.g. MoPt₃ 0.597, Fe₃Pt 0.553, Cu₃Pt 0.551), held down
by the cost pillar - the three-pillar framework correctly penalises expensive
PGM-bearing catalysts despite competitive activity.

## References

- Greeley, J. et al. *Nat. Mater.* **5**, 909 (2006).
- Nørskov, J. K. et al. *J. Electrochem. Soc.* **152**, J23 (2005).
- Oguz, I. C. et al. (2025) - bimetallic HER dataset.
