# Changelog

All notable changes to ASCICat are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.1.0] - 2026-12

Corrections and additions made while preparing the research article.
Rankings of the case studies change slightly (see `case_studies/README.md`).

### Fixed
- Selection probability `prob_top{k}`: a draw counts only if the candidate's
  score is defined, and exact ties are broken at random, so the column sums
  to at most k. New column `frac_nan`.
- Descriptor-uncertainty bootstrap: a missing σ for a defined value now raises
  instead of being read as zero; descriptors scored on a log scale (prices,
  rates) are perturbed log-normally and stay positive.
- Scoring-range bootstrap: docstring matches the mean-one log-normal
  multiplier; parameters equal to zero are reported; fallbacks are counted in
  `result.attrs["n_fallback"]`.
- Entropy weights are computed on min-max normalised columns
  (`normalize=False` restores the 1.0 behaviour).
- Non-finite weights and scorer parameters are rejected; numeric strings in
  YAML parameters (`1e5`) are read as numbers.
- Price table: values checked against USGS Mineral Commodity Summaries 2025
  (2024 estimates); Mo, Re, Sb, Bi, Ge, V and others corrected. Critical-mineral
  flags: Os is not on the US 2025 list; graphite (C), phosphate (P) and
  potash (K) added. Production shares without an MCS table are flagged
  as estimates.
- Wrong or unresolvable references removed or corrected; physics of several
  docstrings corrected (surface-energy argument, *OCHO binds through O,
  US 2025 status of Cu, Ag, Bi, Sn, Pb); design choices labelled as such.

### Added
- `ascicat.prices.composition`: composition parsing and mass-fraction-weighted
  price, HHI (most concentrated constituent, or mass-weighted) and
  critical-mineral flags for any material; `enrich_dataframe` accepts
  formulas (`composition_column=`).

### Changed
- GUI: weights start from the loaded configuration and one weight set is used
  for ranking, plots and sensitivity; the plot menu has ten plot types
  (Pareto front, rank shift, correlation matrix and sensitivity bands added;
  redundant plots removed); "Export all" saves every plot as PNG and PDF.
- Case studies: costs recomputed with mass-fraction weighting
  (`case_studies/prepare_inputs.py`); CO2RR CHO and COCOH apexes anchored on
  fcc Cu in OCx24; OER-oxide activity and stability windows revised.

## [1.0.0] - 2026-06-16

First public release of ASCICat, accompanying the research article.
Five entries below were corrected in 1.1.0 where they
misdescribed the 1.0.0 code (references, OER and NRR defaults, weight
bootstrap, GUI plot count).

### Added

#### Pluggable descriptor architecture
- `DescriptorSpec`, `PillarSpec`, `ReactionConfig`: immutable dataclass
  schema where activity / stability / cost pillars each carry an
  arbitrary list of descriptors with literature-grounded scoring
  functions and literature references attached to each descriptor.
- `ScoringRegistry` with 12 vectorised scoring functions:
  `volcano_linear`, `volcano_gaussian`, `volcano_log`,
  `lower_is_better_linear`, `lower_is_better_log`,
  `higher_is_better_linear`, `higher_is_better_log`,
  `pourbaix_step`, `sigmoid`, `binned`, `binary_guard`, `inverse_linear`.
- `PillarAggregator` with 4 combination rules:
  `weighted_sum`, `geometric_mean`, `min_worst`, `tchebycheff`.
- YAML round-trip on every `ReactionConfig`, so reaction defaults can
  ship alongside paper figures for full reproducibility.

#### Built-in reaction defaults (10 reactions)
- HER acid + alkaline (ΔG_H volcano around 0 eV).
- OER acid + alkaline (ΔG_O−ΔG_OH × η_theo activity; Pourbaix +
  S-number stability for acid, Pourbaix stability for alkaline).
- ORR (ΔG_OH volcano apex 0.92 eV vs RHE; Pt(111) sits ~0.10 eV too
  strong, per Stamenkovic 2007).
- CO2RR - CO, HCOOH, CH4, C2 pathways.
- NRR (|U_L − U_eq| limiting-potential activity + HER-suppression guard).
- Each descriptor carries a `references` field.

#### Auto-pricing
- `prices/element_prices_2026.yaml` - 50+ elements, USD/kg, 2025–2026
  rolling-average snapshot from USGS MCS 2025, JM PGM Report 2025, LME.
- `prices/country_shares_2026.yaml` - country production shares with
  `_estimated: true` flags where USGS does not publish primary data.
- `prices/critical_minerals.yaml` - US 2025 final list (OFR 2025-1047)
  + EU CRM 2023.
- `prices.hhi(element)` and `enrich_dataframe()` for one-call
  candidate-table enrichment.

#### Uncertainty / sensitivity
- `SensitivityAnalyzer.weight_bootstrap(...)` - Gaussian perturbation
  of pillar weights, clipped at zero and renormalised.
- `SensitivityAnalyzer.descriptor_uncertainty_bootstrap(...)` - per-row
  Gaussian noise on every descriptor with a non-empty σ column.
- `SensitivityAnalyzer.scoring_range_bootstrap(...)` - log-normal
  perturbation of scoring-range parameters (`x_min` / `x_max`, etc.).
- All three modes return rank percentile bands (`rank_p5`, `rank_median`,
  `rank_p95`) and ASCI percentile bands; pass `top_k=(...)` to add
  `prob_top{k}` selection probabilities (the fraction of perturbations in
  which a candidate stays within the best k).

#### Decision, analysis and corrections layer
- `select_batch(...)` - diversity-aware batch selection for closed-loop /
  self-driving-lab rounds: greedy farthest-point (Gonzalez 1985) blended
  with the composite score, gated to a high-scoring pool.
- `hypervolume(...)` and `crowding_distance(...)` - Pareto-front quality
  indicators (Zitzler-Thiele 1999; Deb et al. 2002), with
  `ResultsAnalyzer.pareto_hypervolume()`.
- `entropy_weights(...)` / `critic_weights(...)` and
  `ResultsAnalyzer.data_driven_weights(...)` - objective weighting as an
  explicit cross-check (entropy; CRITIC, Diakoulaki 1995).
- `corrections` module - `che_free_energy(...)` (computational hydrogen
  electrode assembly) and `oxygen_chemical_potential_from_water(...)`
  (water-referenced oxygen, bypassing GGA O₂ overbinding; Nørskov 2004).
- `descriptors` module - `selectivity_margin` / `selectivity_descriptor`
  (Hansen 2013), `faradaic_efficiency_descriptor`, and
  `synthesizability_descriptor` (probability or E_hull convention; Sun 2016).
- `cost_descriptor(uncertainty_column=...)` to propagate price volatility
  through the descriptor-uncertainty bootstrap.

#### Visualization, analysis, batch, GUI
- `ResultsVisualizer` - 4-panel publication figure set (3D Pareto,
  volcano, ASCI landscape, top performers) plus combined view and
  optional plotly interactive 3D HTML.
- `ResultsAnalyzer` - Pareto-optimal subset (true 3D non-domination),
  Pearson/Spearman correlation matrix, per-element statistics,
  4-scenario weight comparison with Spearman + Kendall agreement.
- `BatchRunner` - JSON-driven multi-job ASCICat workflow.
- `ascicat` CLI with 12 subcommands (`list-reactions`, `info`,
  `dump-config`, `rank`, `sensitivity`, `enrich-prices`, `figures`,
  `analyze`, `batch`, `examples`, `cite`, `gui`).
- Desktop GUI (PyQt5 + matplotlib) with six plot types in its plot menu and a sensitivity-bootstrap runner.

#### Legacy single-descriptor adapter
- `upgrade_legacy_config(legacy_cfg)` - duck-typed adapter that wraps
  any single-descriptor screening config of shape
  `(activity_descriptor, optimal_value, stability_range, cost_range)`.
  The tests check agreement with the legacy formulae to 1e-12.

### Test suite
- Unit + integration tests across scoring registry, spec layer,
  aggregator, legacy adapter, calculator, sensitivity, prices, reaction
  registry, CLI, viz, analyze, batch.

[Unreleased]: https://github.com/NabKh/ASCICat/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/NabKh/ASCICat/releases/tag/v1.1.0
[1.0.0]: https://github.com/NabKh/ASCICat/releases/tag/v1.0.0
