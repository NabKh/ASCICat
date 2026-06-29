# Maintainer notes

These notes cover tasks that fall on the package maintainer rather than
on end users. Audience: anyone preparing a tagged release or refreshing
the bundled snapshot data.

## Refreshing the bundled price / supply / criticality YAMLs

The package ships three snapshot YAML files under
`ascicat/prices/`:

| File | What it holds | Source |
|---|---|---|
| `element_prices_<YYYY>.yaml` | USD/kg per element (rolling 12-month average) | USGS Mineral Commodity Summaries; Johnson Matthey PGM Market Report; LME / Argus / Asian Metal |
| `country_shares_<YYYY>.yaml` | Country-level production share, % | USGS MCS country production tables |
| `critical_minerals.yaml` | US 2025 final list + EU CRM 2023 binary flags | USGS OFR 2025-1047; EU Commission CRM list 2023 |

Each file embeds its `snapshot_year`. Refresh annually after USGS
publishes the new MCS (typically late January / early February).

### Refresh procedure (manual - no automated fetcher ships with the package)

The package does **not** ship an automated PDF-scraping fetcher. The
bundled YAMLs are intentionally curated by hand because:

1. USGS publishes commodity prices as PDF tables; reliable parsing
   requires per-element heuristics that drift between report years.
2. PGM prices are best taken from the Johnson Matthey free PDF rather
   than from USGS (USGS lags by ~12 months for PGMs).
3. REE / minor-metal prices require Argus or Asian Metal subscriptions;
   spot quotes can move 2–5× year-over-year and need a human sanity
   check.

The annual refresh therefore looks like:

1. Download
   - USGS Mineral Commodity Summaries (PDF):
     <https://pubs.usgs.gov/publication/mcs2026> (replace year).
   - Johnson Matthey PGM Market Report (PDF, free):
     <https://matthey.com/products-and-markets/pgms-and-circularity/pgm-management/pgm-market-report>.
   - USGS OFR critical-minerals list (PDF):
     <https://pubs.usgs.gov/publication/ofr20251047> (replace year).
   - EU CRM list update (HTML):
     <https://single-market-economy.ec.europa.eu/sectors/raw-materials/areas-specific-interest/critical-raw-materials_en>.

2. For each element in `element_prices_<prev>.yaml`, look up the
   refreshed USD/kg value in the source documents above, take a 12-month
   rolling average where intra-year volatility is high (PGMs, REEs),
   and update the value. Round consistently (3 sig figs is plenty given
   the 50%+ year-on-year noise on minor metals).

3. For `country_shares_<YYYY>.yaml`, copy the USGS country-production
   table directly. Where USGS does not break out shares (Os, some REEs)
   keep the existing entry and the `_estimated: true` flag.

4. For `critical_minerals.yaml`, set the binary flags from the new US
   and EU lists.

5. Bump `snapshot_year` in all three files.

6. Run the test suite - `tests/test_prices.py` will fail loudly if a
   referenced element disappears or if HHI computes outside the
   expected envelope.

7. Add an entry to `CHANGELOG.md` under the "Changed" subsection of the
   forthcoming release: *"Refreshed bundled price / supply / criticality
   YAMLs to snapshot year YYYY"*.

`ascicat/prices/fetch_usgs.py` is a documented placeholder for a
future automated refresher; it currently exits with an error if run, by
design - the YAMLs are sourced manually as described above. If you do
implement automation, the install path is
`pip install -e ".[prices-live]"` and the optional deps already include
`requests`.

## Cutting a release

1. Run `pytest -ra` locally; CI must also be green.
2. Bump the version in `ascicat/__init__.py` (single source of truth).
   Update `CITATION.cff::version` and `CITATION.cff::date-released` to
   match.
3. Move the `## [Unreleased]` block in `CHANGELOG.md` into a fresh
   `## [X.Y.Z] - YYYY-MM-DD` heading. Add a new empty `## [Unreleased]`
   above it.
4. Commit on `main` with message `release: vX.Y.Z`.
5. Tag: `git tag -a vX.Y.Z -m "ASCICat vX.Y.Z"`. Push tag.
6. Build sdist + wheel: `python -m build` (requires `pip install build`).
7. Twine upload: `python -m twine upload dist/*`.
8. Open a GitHub Release pointing at the tag; paste the CHANGELOG
   section as the release notes.

## Adding a new built-in reaction

1. Add a module under `ascicat/reactions/<name>.py` exposing
   `default_config() -> ReactionConfig`.
2. Every numerical default in the config must carry a DOI in its
   descriptor's `references=` tuple. No exceptions.
3. Register the factory in
   `ascicat/reactions/__init__.py::_REGISTRY`.
4. Write a test under `tests/test_reactions/` that loads the default
   config, runs `cfg.all_required_columns()`, and constructs a small
   candidate dataframe with those columns. The reaction-registry test
   already enforces the "every descriptor has ≥ 1 DOI" rule.

## Adding a new scoring function

1. Add the function to `ascicat/scoring_registry.py` decorated with
   `@ScoringRegistry.register("<name>")`.
2. Output must be clipped to `[0, 1]` and propagate NaN inputs to NaN
   outputs.
3. Unit test in `tests/test_scoring_registry.py` - at least one
   analytical sanity-check case (peak / floor / midpoint) plus NaN
   propagation.
4. Document the *physics* behind the shape in the function's docstring,
   with at least one DOI to the originating paper.
