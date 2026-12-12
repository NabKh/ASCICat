<p align="center">
  <img src="logo/logo.png" alt="ASCICat logo" width="180">
</p>

# ASCICat: Activity, Stability, Cost integrated catalyst discovery

[![tests](https://github.com/NabKh/ASCICat/actions/workflows/tests.yml/badge.svg)](https://github.com/NabKh/ASCICat/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](https://pypi.org/project/ascicat)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![status](https://img.shields.io/badge/version-1.0.0-green)](CHANGELOG.md)
[![DOI](https://img.shields.io/badge/DOI-pending-lightgrey)](CITATION.cff)

ASCICat ranks electrocatalyst candidates by combining three pillars
(**Activity**, **Stability**, **Cost**) into a single transparent, weighted
composite score:

```
φ_ASCI  =  w_A · S_A  +  w_S · S_S  +  w_C · S_C
```

Each pillar is **pluggable**: the user picks descriptors that match
their data and the reaction's mechanism, and ASCICat applies a
scoring function to each (Sabatier-style volcano, Pourbaix step,
log-cost normalisation, supply-concentration index, …). Each built-in
default records its provenance: values taken from the literature carry the
reference, and values that are ASCICat's own design choices (widths,
windows, weights, penalties) are labelled as such. Rankings that depend on
those choices can be tested with the sensitivity tools.

ASCICat grew out of the activity-stability-cost assessment of HER
bimetallics in Oguz et al., *ACS Catal.* **15**, 19461 (2025),
doi:10.1021/acscatal.5c04967, and generalises it to any reaction and to
computed or measured descriptors.

> **Version 1.0.0**: first release, accompanying the research article.

---

## What ASCICat does

ASCICat is a **scoring layer**, not a search engine. The user supplies a
candidate dataframe (one row per catalyst) with the descriptor columns
relevant to the reaction (e.g. ΔG_H, surface energy, $/kg, HHI), picks
a reaction config (built-in or custom YAML) and gets back a ranked
table with per-pillar scores, a composite ASCI score, and a 1-based
rank column.

| Pillar | Theoretical descriptors | Experimental descriptors |
|---|---|---|
| **Activity** | ΔE_ads, ΔG (CHE-corrected), U_L, η_theo, d-band centre, generalised coordination number, BEP intercepts | log(i₀), TOF, onset potential, η at 10 mA/cm², Tafel slope, mass/specific activity, Faradaic efficiency |
| **Stability** | Surface energy γ, bulk-Pourbaix ΔG_pbx, surface Pourbaix, E_hull, vacancy formation energies, ML-stability score | Cherevko S-number, chronopotentiometry degradation rate, AST cycles, ECSA retention, ICP-MS leaching rate |
| **Cost** | $/kg, $/mol, $/m²_ECSA, abundance, production rate, HHI supply index, US 2025 + EU CRM 2023 critical-mineral flags, embodied CO2, recyclability | - |

Multi-descriptor pillars combine via `weighted_sum`, `geometric_mean`,
`min_worst`, or Tchebycheff (utopia-distance) aggregators. Constraints
(e.g. "not on the US critical-minerals list") are expressed as binary
guards that multiply the pillar score: hard with `fails_score=0`, soft
otherwise (the built-in critical-mineral guards are soft, 0.7 or 0.8).

Material cost, supply concentration and critical-mineral flags can be
computed for any composition (`Cu3Pt`, `Co(BiO3)2`, `Pt-0.5-Au-0.5`) with
`ascicat.prices.enrich_dataframe(df, composition_column="formula")`:
prices are weighted by mass fraction (USD per kg of material), the HHI of a
material is that of its most concentrated constituent by default, and an
element missing from the bundled tables gives NaN rather than a silent
"not critical".

Built-in reaction defaults cover common electrocatalysis reactions:

```
HER (acid + alkaline)
OER (acid + alkaline)
ORR
CO2RR (CO, HCOOH, CH4, C2)
NRR
```

### Beyond ranking: decision, analysis and corrections

ASCICat also provides:

- **Selection probability** — `top_k=` on any sensitivity bootstrap adds a
  `prob_top{k}` column: the fraction of perturbations in which a candidate
  stays within the best *k*, the decision-relevant quantity for "what to make
  next".
- **Diverse batch selection** — `select_batch` returns a high-scoring *and*
  mutually diverse batch (greedy farthest-point blended with the composite
  score) for a self-driving-lab round.
- **Pareto quality indicators** — `hypervolume` and `crowding_distance` on the
  Pareto front, alongside the existing non-domination subset.
- **Data-driven weight cross-checks** — `entropy_weights` / `critic_weights`
  (objective weighting as a check on, never a replacement for, a deliberate
  choice).
- **DFT reference corrections** — `che_free_energy` and
  `oxygen_chemical_potential_from_water` to correct descriptors before scoring.
- **Selectivity and synthesizability descriptors** — `selectivity_margin` /
  `selectivity_descriptor`, `faradaic_efficiency_descriptor`, and
  `synthesizability_descriptor`.

---

## Install

```bash
# From PyPI (when released):
pip install ascicat

# Pre-release, from a local clone:
git clone https://github.com/NabKh/ASCICat.git
cd ASCICat
pip install -e ".[dev,notebooks]"
```

Python ≥ 3.10. Runtime deps: `numpy`, `pandas`, `pyyaml`, `scipy`,
`matplotlib`. Optional extras:

| Extra | Purpose |
|---|---|
| `[dev]` | `pytest`, `hypothesis`, `ruff`, `mypy` |
| `[notebooks]` | Jupyter + plotly for tutorial notebooks and interactive 3D figures |
| `[gui]` | PyQt5 + matplotlib desktop GUI launched via `ascicat gui` |
| `[prices-live]` | `requests` for the (manual) price-YAML refresh; see [`MAINTAINING.md`](MAINTAINING.md) |

---

## Quickstart

```python
import pandas as pd
from ascicat import ASCICalculator, get_default_config
from ascicat.prices import enrich_dataframe

cfg = get_default_config("HER")    # 10 reactions built in; see list_reactions()

df = pd.DataFrame({
    "name":           ["Pt", "Pd", "Ni", "Cu3Pt", "Au", "Cu"],
    "dG_H":           [-0.09, -0.18, -0.28, -0.05, 0.30, 0.10],   # eV
    "surface_energy": [ 2.49,  2.00,  2.45,  2.10, 1.51, 1.79],   # J/m²
})
# price (USD/kg, mass-weighted), HHI and critical flag from the bundled tables
df = enrich_dataframe(df, composition_column="name")

ranked = ASCICalculator(cfg).rank(df).sort_values("rank")
print(ranked[["name", "S_activity", "S_stability", "S_cost", "ASCI_score", "rank"]])
```

Jupyter notebooks in [`tutorials/`](tutorials):

- [`tutorial_01_quickstart.ipynb`](tutorials/tutorial_01_quickstart.ipynb): load config, rank, interpret, weight sensitivity
- [`tutorial_02_descriptor_flexibility.ipynb`](tutorials/tutorial_02_descriptor_flexibility.ipynb): same dataset, swap stability descriptor, ranking shifts
- [`tutorial_03_multi_reaction_screening.ipynb`](tutorials/tutorial_03_multi_reaction_screening.ipynb): CO2RR three pathways + OER on oxides

---

## Command-line interface

```text
ascicat list-reactions
ascicat info OER --pathway acid
ascicat dump-config HER -o her.yaml          # export YAML for editing
ascicat rank --reaction HER -i her.csv -o ranked.csv [--weights 0.5,0.3,0.2]
ascicat sensitivity --reaction HER -i her.csv -o sens.csv -n 1000
ascicat enrich-prices -i raw.csv -o priced.csv
ascicat figures --reaction OER --pathway acid -i oer.csv -o figs/
ascicat analyze --reaction HER -i her.csv -o results/ --weight-scenarios
ascicat batch batch.json
ascicat examples --reaction HER -o quickdemo --with-figures
ascicat cite                                  # print BibTeX
ascicat gui                                   # launch the desktop PyQt5 GUI
```

---

## Repository layout

```
ASCICat/
├── .github/
│   ├── ISSUE_TEMPLATE/        # bug-report / feature-request forms
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── workflows/tests.yml    # pytest matrix: ubuntu × {3.10, 3.11, 3.12, 3.13} + macos
├── ascicat/
│   ├── spec.py                # DescriptorSpec / PillarSpec / ReactionConfig
│   ├── scoring_registry.py    # 12 scoring functions
│   ├── aggregator.py          # 4 pillar combination rules
│   ├── calculator.py          # ASCICalculator, main orchestrator
│   ├── sensitivity.py         # weight + descriptor uncertainty bootstrap
│   ├── viz.py                 # ResultsVisualizer (publication figures)
│   ├── analyze.py             # ResultsAnalyzer (Pareto / correlations / per-element)
│   ├── batch.py               # BatchRunner (JSON-driven multi-job)
│   ├── cli.py                 # `ascicat` CLI entry point
│   ├── gui.py                 # PyQt5 desktop GUI
│   ├── legacy.py              # upgrade_legacy_config, wrap older single-descriptor configs
│   ├── reactions/             # 10 built-in reaction defaults with DOIs
│   └── prices/                # bundled price + supply + criticality YAMLs
├── tests/                     # pytest suite
├── tutorials/                 # 3 Jupyter notebooks
├── case_studies/              # 4 reproducible case studies with data + configs
├── quickdemo/                 # minimal CSV + ranked output for quick testing
├── pyproject.toml             # single source of build / dependency truth
├── MANIFEST.in
├── README.md                  (this file)
├── CHANGELOG.md
├── CITATION.cff               (machine-readable citation; rendered by GitHub)
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md         (Contributor Covenant 2.1)
├── MAINTAINING.md             (price-YAML refresh procedure + release checklist)
└── LICENSE                    (MIT)
```

The layout follows the conventions used by comparable scientific
Python packages (`pymatgen`, `fairchem`, `mace-torch`, `ase`):

- `<package>/` layout: prevents accidental imports from the
  working directory and forces tests to run against installed code;
  see the [Python Packaging User Guide](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/).
- `tests/` at repository root, pytest discovered via `pythonpath = ["."]`.
- `pyproject.toml` as the single build / dependency / lint / test config.
- `.github/workflows/` for CI; `.github/ISSUE_TEMPLATE/` for structured
  issue forms.

---

## Reproducibility

Every `ReactionConfig` round-trips losslessly through YAML. Ship the
YAML alongside any paper figure for full reproducibility:

```python
yaml_str = cfg.to_yaml()                 # human-readable canonical form
cfg2 = ReactionConfig.from_yaml(yaml_str)
assert cfg2.to_dict() == cfg.to_dict()
```

The bundled `prices/` YAMLs record their `snapshot_year`. Record this
field in any analysis manifest so reviewers know which USGS / Johnson
Matthey / EU snapshot was used.

---

## Wrapping a legacy single-descriptor config

For users with prior screening configs of the shape
`(activity_descriptor, optimal_value, stability_range, cost_range)`,
the legacy adapter wraps them losslessly into the multi-descriptor
schema, without requiring the legacy code to be installed (it is
duck-typed on attribute access):

```python
from ascicat import upgrade_legacy_config
cfg = upgrade_legacy_config(legacy_cfg)
```

`tests/test_legacy_adapter.py` checks, to 1e-12, that the adapted
configuration implements the legacy single-descriptor formulae (the legacy
code itself is not part of this repository).

---

## License

MIT. See [`LICENSE`](LICENSE).

---

## How to cite

If you use ASCICat in published work, cite the software record (the
machine-readable form is in [`CITATION.cff`](CITATION.cff); GitHub
renders the "Cite this repository" button from it) and, once it is
out, the accompanying article:

```bibtex
@software{Khossossi_ASCICat,
  author  = {Khossossi, Nabil},
  title   = {{ASCICat: Activity-Stability-Cost Integrated Catalyst Discovery}},
  year    = {2026},
  url     = {https://github.com/NabKh/ASCICat},
  version = {1.0.0}
}
```

The CLI shortcut `ascicat cite` prints both the BibTeX block above and
a plain-text form.
