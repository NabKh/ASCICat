# CS3 - CO2RR three pathways on OCx24 surfaces

## Scope

One framework, three CO2RR products. The pathways share the stability and cost
pillars; only the activity descriptor's intermediate and apex change.

## Data

- `data/co2rr_co_dataset.csv` (55,913 rows), `data/co2rr_cho_dataset.csv`
  (55,925), `data/co2rr_cocoh_dataset.csv` (55,918).
- **Source**: Abed, J. et al., *Open Catalyst Experiments 2024 (OCx24)*,
  arXiv:2411.11783 (preprint), computed table `comp_df_241022.csv`
  (https://dl.fbaipublicfiles.com/opencatalystproject/data/ocx24/comp_df_241022.csv,
  md5 9e75b95bb1a2ae691f07cf630eac3378), CC BY 4.0.
- **Selection**: binary surfaces (two elements) that carry an OCx24 cleavage
  energy (55,981 in OCx24), keeping those whose adsorption energy of the
  pathway's intermediate lies within ±3 eV (an outlier filter applied when the
  files were built; it removes 68, 56 and 63 surfaces). The selection was
  re-derived from the OCx24 table and matches the files exactly.
- **Columns taken unchanged from OCx24** (checked row by row against the
  table): `DFT_ads_E_C`, `DFT_ads_E` / `DFT_ads_E_CO`, `DFT_ads_E_CHO`,
  `DFT_ads_E_COCOH` = `C_min_sp_e`, `CO_min_sp_e`, `CHO_min_sp_e`,
  `COCOH_min_sp_e` (VASP, RPBE, AdsorbML pipeline); `surface_energy` = OCx24
  `cleavage_energy`. OCx24 does not state its units; they are J/m²: for pure
  metals, where the cleavage energy equals the surface energy, OCx24 gives
  Cu(111) 1.10, Pd(111) 1.11, Ag and Au about 0.6-0.7, the magnitudes of metal
  surface energies in J/m² (in eV/Å² they would be 16 times too large). In each pathway file `DFT_ads_E` holds the energy of that
  pathway's intermediate.
- **Computed here**: `Cost`, mass-fraction-weighted price of the material
  composition `slab_comp` from the bundled USGS MCS 2025 table
  (`../prepare_inputs.py`).

## Activity apexes

| Pathway | Intermediate | x★ (eV) | Source |
|---|---|---|---|
| CO (2e⁻) | *CO | −0.67 | Optimum of the CO-reduction volcano of Liu et al. (2017), converted to RPBE electronic energy by Tran & Ulissi (2018) and used by OCx24 to select C2+ candidates; it describes the CO binding suited to the further reduction of CO, not the release of CO as a product |
| CH₄ (8e⁻) | *CHO | −0.22 | Median over the nine facets of fcc Cu (mp-30) in OCx24 (design rule) |
| C₂ (12e⁻) | *COCOH | −0.42 | Median over the nine facets of fcc Cu (mp-30) in OCx24 (design rule) |

No published optimum exists for *CHO and *COCOH on this energy scale, so the
apex is anchored on copper, the reference catalyst for CH₄ and C₂ products.
For comparison, the same fcc-Cu median for *CO is −0.70 eV, close to the
published −0.67 eV. σ = 0.15 eV for all three is a design choice. The
anchors can be recomputed with `prepare_inputs.cu_anchor()`.

## Result (ASCICat 1.0.0)

| Pathway | Top 1 | ASCI |
|---|---|---|
| CO | CdCu | 0.910 |
| CHO | CuZn | 0.903 |
| COCOH | CdCu | 0.911 |

## References

- Abed, J. et al. arXiv:2411.11783 (2024). doi:10.48550/arXiv.2411.11783
- Liu, X. et al. *Nat. Commun.* **8**, 15438 (2017). doi:10.1038/ncomms15438
- Tran, K. & Ulissi, Z. W. *Nat. Catal.* **1**, 696 (2018). doi:10.1038/s41929-018-0142-1
- Nitopi, S. et al. *Chem. Rev.* **119**, 7610 (2019). doi:10.1021/acs.chemrev.8b00705
