# Contributing to ASCICat

Thanks for considering a contribution to ASCICat. Contributions that
improve scientific correctness, descriptor breadth, or reproducibility
are especially welcome.

This document covers: getting set up, what kinds of contributions fit
the project, how to run the test suite, and how to file a patch.

## Code of Conduct

This project follows the [Contributor Covenant 2.1](CODE_OF_CONDUCT.md).
By participating you agree to abide by its terms.

## Quick development setup

```bash
git clone https://github.com/NabKh/ASCICat.git
cd ASCICat
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebooks]"
pytest -ra
```

Python ≥ 3.10 required. Runtime dependencies are `numpy`, `pandas`,
`scipy`, `pyyaml`, `matplotlib`. Optional extras: `gui` (PyQt5 desktop GUI +
plotly), `notebooks` (Jupyter + plotly), `prices-live` (network refresh
of price YAMLs - see [`MAINTAINING.md`](MAINTAINING.md)).

## What kinds of contributions fit the project

Especially welcome:

- **New descriptor scoring functions** that are grounded in the
  electrocatalysis literature (with a DOI to a peer-reviewed paper).
  Add them to `ascicat/scoring_registry.py` and unit-test in
  `tests/test_scoring_registry.py`.
- **New built-in reaction defaults** for reactions not yet covered
  (e.g. CER, methanol oxidation, formate oxidation). Add a module
  under `ascicat/reactions/`, register it in
  `ascicat/reactions/__init__.py::_REGISTRY`, and provide a
  test in `tests/test_reactions/`. Every numeric default must cite a
  DOI in its `references=` list.
- **Refreshed price / supply-share / critical-minerals YAMLs** - see
  [`MAINTAINING.md`](MAINTAINING.md) for the procedure.
- **Bug reports** with a minimal reproducer (input dataframe + config +
  observed vs expected output).
- **Case studies** - datasets, analysis scripts, or notebooks that
  demonstrate ASCICat on a real catalyst benchmark.

Out of scope for this project:

- Microkinetic modelling (use [CatMAP](https://github.com/SUNCAT-Center/catmap)).
- ML-potential training (use [MACE](https://github.com/ACEsuit/mace),
  [fairchem](https://github.com/facebookresearch/fairchem), etc.).
- Active-learning / Bayesian-optimisation orchestrators (out of scope -
  ASCICat is a scoring layer, not a search engine).

## Testing

The full suite runs in well under a minute:

```bash
pytest -ra                    # all tests
pytest tests/test_calculator.py     # one module
pytest -k "scoring"           # by keyword
pytest --cov=ascicat -ra  # with coverage
```

The `pytest.ini_options.filterwarnings = ["error", ...]` setting
promotes warnings to errors. If you trigger a `UserWarning`,
`DeprecationWarning`, or `RuntimeWarning`, fix the cause rather than
silencing the warning.

`tests/conftest.py::synthetic_her_dataset` is the shared fixture used
across integration tests - keep its 6 catalysts and column structure
stable so other tests don't drift.

## Coding standards

- **Style**: ruff (`ruff check ascicat tests`). The project allows physics
  identifiers (`dG_H`, `ΔG_pbx`) - see `pyproject.toml`.
- **Types**: type hints encouraged; mypy strict-mode is on the wishlist
  but not enforced yet.
- **Docstrings**: NumPy style. For every new descriptor /
  reaction-default, the docstring **must** cite the DOI(s) of the
  paper(s) the parameter values are taken from.
- **Comments**: only when the *why* is non-obvious. A reader should
  not have to guess why sigma is 0.15 eV - name the paper.
- **No demo / placeholder code** in the main package. If something is genuinely
  pending, raise `NotImplementedError` and add a `TODO(<github-issue>)`
  comment with a link to the tracking issue.

## Submitting changes

1. Open an issue first for non-trivial changes (>50 LoC). A 5-line
   problem description saves both of us an afternoon.
2. Branch from `main`, write your patch, add or update tests.
3. Run `pytest -ra` and `ruff check ascicat tests`.
4. Open a PR with a description that explains *what* and *why*. Link
   the issue.
5. CI must pass before review.

## Licence on contributions

By contributing you agree your contribution is licensed under the
project's MIT licence - see [`LICENSE`](LICENSE).
