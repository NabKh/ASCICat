# CS2 - HER with bulk-Pourbaix stability (descriptor flexibility)

## Scope

**Same 361 HER candidates as CS1**, but stability descriptor swapped
from surface energy γ → bulk-Pourbaix decomposition energy. The ranking
shifts when the stability descriptor changes - proof that ASCICat's
three pillars are genuinely pluggable.

## Data

- **File**: `data/her_pourbaix_dataset.csv`
- **Rows**: 361 (same candidates as CS1, with Pourbaix columns added)
- **Activity + cost**: same columns as CS1, from the published Oguz et al. (2025) dataset.
- **Pourbaix data**: bulk-Pourbaix decomposition energies computed for this work using Materials Project entries via `MPRester.get_pourbaix_entries()` + `pymatgen.PourbaixDiagram` (Persson et al. 2012). These Pourbaix values are **not** part of the Oguz et al. dataset.
- **Join key**: `bulk_id` (mp-XXXXX format).

## Descriptors

| Column | Pillar | Role |
|---|---|---|
| `DFT_ads_E` | Activity | Same as CS1 - volcano scoring |
| `decomp_pH0_V0` | Stability | Pourbaix at U=0 V, pH=0 - soft step (τ=0.05) |
| `decomp_pH0_Vneg05` | Stability | Pourbaix at U=−0.5 V, pH=0 - soft step (τ=0.05) |
| `Cost` | Cost | Same as CS1 - log-normalised |

Two stability descriptors aggregated with `min_worst` - a candidate
is only "stable" if it survives **both** operating conditions.

## Configuration

See `cs2_her_pourbaix.yaml` for the full YAML config, or `config.py`
to build it programmatically.

## Scientific result

- Sb-rich PGM-free phases that scored high in CS1 (γ-stable but
  potentially aqueous-unstable) **demote** under Pourbaix stability.
- Pt-containing phases with high γ but excellent Pourbaix stability
  **rise** - Cu₃Pt becomes top-1 (ASCI = 0.751).
- This ranking shift demonstrates the importance of descriptor choice
  in catalyst screening.

## References

- Greeley, J. et al. *Nat. Mater.* **5**, 909 (2006).
- Oguz, I. C. et al. (2025).
- Persson, K. A. et al. *Phys. Rev. B* **85**, 235438 (2012).
- Singh, A. K. et al. *Chem. Mater.* **29**, 10159 (2017).
- Patel, A. M. et al. *Phys. Chem. Chem. Phys.* **21**, 25323 (2019).
