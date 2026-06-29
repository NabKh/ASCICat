# Changelog

All notable changes to ASCICat are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-06-16

First public release of ASCICat, accompanying the research article.

### Added

#### Pluggable descriptor architecture
- `DescriptorSpec`, `PillarSpec`, `ReactionConfig`: immutable dataclass
  schema where activity / stability / cost pillars each carry an
  arbitrary list of descriptors with literature-grounded scoring
  functions and DOI references attached to each numerical default.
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
- OER acid + alkaline (ΔG_O−ΔG_OH × η_theo activity, Pourbaix +
  S-number stability).
- ORR (ΔG_OH volcano apex 0.92 eV vs RHE; Pt(111) sits ~0.10 eV too
  strong, per Stamenkovic 2007).
- CO2RR - CO, HCOOH, CH4, C2 pathways.
- NRR (ΔG_N₂H volcano + HER-suppression guard).
- Every numeric parameter is referenced inline to a peer-reviewed DOI.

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
  of pillar weights with simplex projection.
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
- Desktop GUI (PyQt5 + matplotlib) with twelve plot types and sensitivity-bootstrap runner.

#### Legacy single-descriptor adapter
- `upgrade_legacy_config(legacy_cfg)` - duck-typed adapter that wraps
  any single-descriptor screening config of shape
  `(activity_descriptor, optimal_value, stability_range, cost_range)`.
  Numerical equivalence with the legacy single-descriptor pipeline is
  verified to 1e-12 in `tests/test_legacy_adapter.py`.

### Test suite
- Unit + integration tests across scoring registry, spec layer,
  aggregator, legacy adapter, calculator, sensitivity, prices, reaction
  registry, CLI, viz, analyze, batch.

[Unreleased]: https://github.com/NabKh/ASCICat/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/NabKh/ASCICat/releases/tag/v1.0.0
