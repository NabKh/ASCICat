# CS3 - CO₂RR three pathways

## Scope

Three CO₂RR pathways with three pathway-specific Sabatier optima,
demonstrating ASCICat's per-reaction tunable scoring. The same framework
ranks candidates for CO, CH₄, and C₂H₄ production by changing only the
volcano apex parameter.

## Data

- `data/co2rr_co_dataset.csv` - CO production pathway (~55k rows)
- `data/co2rr_cho_dataset.csv` - CHO/methanol pathway (~55k rows)
- `data/co2rr_cocoh_dataset.csv` - C–C coupling pathway (~55k rows)
- **Source**: derived from Open Catalyst 2024 (OCx24); Shuaibi et al. (2024).

## Pathway-specific parameters

| Pathway | x★ (eV) | σ (eV) | E₀ (V vs RHE) |
|---|---|---|---|
| CO (2e⁻ → CO) | −0.67 | 0.15 | −0.11 |
| CHO (8e⁻ → CH₄) | −0.48 | 0.15 | +0.17 |
| COCOH (12e⁻ → C₂H₄) | −0.32 | 0.15 | +0.08 |

All three share the same stability (surface energy γ) and cost
(composition-weighted USGS price) descriptors.

## Configuration

See `cs3_co2rr_co.yaml`, `cs3_co2rr_cho.yaml`, `cs3_co2rr_cocoh.yaml`
for the full YAML configs, or `config.py` to build them programmatically.

## How to run

### GUI
1. `ascicat gui`
2. Load one of the three data CSVs
3. Load the matching YAML config
4. Calculate ASCI → view ranked table and plots

### Python
```python
from ascicat import ASCICalculator, ReactionConfig
import pandas as pd, yaml

with open("cs3_co2rr_co.yaml") as f:
    cfg = ReactionConfig.from_dict(yaml.safe_load(f))

df = pd.read_csv("data/co2rr_co_dataset.csv")
ranked = ASCICalculator(cfg).rank(df)
print(ranked.nlargest(5, "ASCI_score"))
```

## Top hits

| Pathway | Top-1 | ASCI |
|---|---|---|
| CO | CdCu | 0.904 |
| CHO | CdCu | 0.902 |
| COCOH | CuZn | 0.910 |

## References

- Peterson, A. A. & Nørskov, J. K. *J. Phys. Chem. Lett.* **1**, 3192 (2010).
- Shuaibi, M. et al. (2024) - OCx24 dataset.
