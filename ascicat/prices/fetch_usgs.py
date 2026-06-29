"""Annual maintenance script - fetch USGS Mineral Commodity Summaries data.

Run once a year and commit the updated YAML files. **This is a maintainer
script, not invoked by users at runtime.** The bundled YAMLs ship with
the package so end users don't depend on network access.

Usage
-----
::

    python -m ascicat.prices.fetch_usgs --year 2027 --out-dir src/ascicat/prices

What it does
------------
1. Fetches per-element MCS PDFs from
   ``https://pubs.usgs.gov/periodicals/mcsXXXX/mcsXXXX-{element}.pdf``.
2. Extracts spot price + 5-year average + country production shares
   using a fragile but tractable PDF-table parser
   (``pdfplumber``-based; install ``pip install ascicat[prices-live]``).
3. Cross-checks against the London Metal Exchange free quotes for base
   metals (Cu, Al, Ni, Zn, Pb, Sn) and Johnson Matthey PGM Market
   Reports for Pt/Pd/Rh/Ru/Ir/Os.
4. Writes ``element_prices_<YYYY>.yaml`` and
   ``country_shares_<YYYY>.yaml``.

The maintainer reviews the diff against the prior year, sanity-checks
suspicious moves (e.g. Rh prices have moved 5× in a year before), and
commits.

This module's body intentionally left as a stub that documents the
intended workflow rather than executing network calls - to keep the
package importable without network dependencies and to keep tests
hermetic. Implement the body when refreshing for real.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:  # pragma: no cover  (maintainer script, not in test path)
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--year", type=int, required=True, help="Snapshot year (e.g. 2027)"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for the YAML files (typically src/ascicat/prices)",
    )
    args = parser.parse_args()

    print(
        "fetch_usgs.py is a documented stub. To refresh prices, implement\n"
        "the body of this module per the workflow described in the module\n"
        "docstring, install the optional 'prices-live' extra, and run again:\n"
        "  pip install -e .[prices-live]\n"
        f"  python -m ascicat.prices.fetch_usgs --year {args.year} "
        f"--out-dir {args.out_dir}\n"
    )
    raise SystemExit(
        "fetch_usgs.py: stub - implement before running. See module docstring."
    )


if __name__ == "__main__":  # pragma: no cover
    main()
