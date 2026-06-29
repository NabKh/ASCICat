"""Command-line interface for ASCICat.

After ``pip install`` (or ``pip install -e .``) the ``ascicat`` command is
on ``$PATH``. Twelve subcommands::

    ascicat list-reactions
    ascicat info <reaction> [--pathway P]
    ascicat dump-config <reaction> [--pathway P] -o config.yaml
    ascicat rank ((--reaction R [--pathway P]) | --config FILE)
                 -i INPUT -o OUTPUT [--weights wA,wS,wC]
                 [--include-descriptor-scores / --no-descriptor-scores]
    ascicat sensitivity ((--reaction R [--pathway P]) | --config FILE)
                        -i INPUT -o OUTPUT
                        [-n N] [--mode {weights,descriptor}] [--sigma σ] [--seed S]
    ascicat enrich-prices -i INPUT -o OUTPUT
                          [--element-column COL] [--add-eu-crm]
    ascicat figures ((--reaction R [--pathway P]) | --config FILE)
                    -i INPUT -o OUTDIR [--weights wA,wS,wC]
                    [--formats png,pdf,svg] [--dpi N]
                    [--n-top N] [--interactive]
    ascicat analyze ((--reaction R [--pathway P]) | --config FILE)
                    -i INPUT -o OUTDIR [--weights wA,wS,wC]
                    [--top-n N] [--correlation {pearson,spearman}]
                    [--element-column COL] [--weight-scenarios]
    ascicat batch <config.json>
    ascicat examples [--reaction R] [-o OUTDIR] [--with-figures]
    ascicat cite [--format {bibtex,plain}]
    ascicat gui [--port N] [--host H]

Input / output formats are inferred from extension: ``.csv``, ``.tsv``,
``.json``, ``.xlsx`` / ``.xls``. The CLI exits 0 on success, 1 on a
user-visible error (bad arguments, missing columns, unknown reaction).

Design note
-----------
All actual scoring happens in the library; the CLI is a thin wrapper.
Tests in ``tests/test_cli.py`` exercise each subcommand on temp files.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ascicat import (
    ASCICalculator,
    ReactionConfig,
    ResultsAnalyzer,
    ResultsVisualizer,
    SensitivityAnalyzer,
    __version__,
    get_default_config,
    list_reactions,
    run_batch,
)
from ascicat.analyze import DEFAULT_WEIGHT_SCENARIOS
from ascicat.prices import enrich_dataframe, get_snapshot_year

# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


_READERS = {
    ".csv": lambda p: pd.read_csv(p),
    ".tsv": lambda p: pd.read_csv(p, sep="\t"),
    ".json": lambda p: pd.read_json(p),
    ".xlsx": lambda p: pd.read_excel(p),
    ".xls": lambda p: pd.read_excel(p),
}

_WRITERS = {
    ".csv": lambda df, p: df.to_csv(p, index=False),
    ".tsv": lambda df, p: df.to_csv(p, sep="\t", index=False),
    ".json": lambda df, p: df.to_json(p, orient="records", indent=2),
    ".xlsx": lambda df, p: df.to_excel(p, index=False),
    ".xls": lambda df, p: df.to_excel(p, index=False),
}


def _read_input(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix not in _READERS:
        raise SystemExit(
            f"unsupported input format {suffix!r}; "
            f"supported: {sorted(_READERS)}"
        )
    return _READERS[suffix](path)


def _write_output(df: pd.DataFrame, path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix not in _WRITERS:
        raise SystemExit(
            f"unsupported output format {suffix!r}; "
            f"supported: {sorted(_WRITERS)}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    _WRITERS[suffix](df, path)


def _load_config(
    reaction: str | None, pathway: str | None, config_path: Path | None
) -> ReactionConfig:
    """Resolve --reaction or --config into a ReactionConfig."""
    if config_path is not None:
        return ReactionConfig.from_yaml(config_path.read_text(encoding="utf-8"))
    if reaction is None:
        raise SystemExit("must specify either --reaction or --config")
    try:
        return get_default_config(reaction, pathway)
    except KeyError as exc:
        raise SystemExit(f"unknown reaction/pathway: {exc}") from exc


def _parse_weights(spec: str | None) -> tuple[float, float, float] | None:
    if spec is None:
        return None
    try:
        parts = [float(x) for x in spec.split(",")]
    except ValueError as exc:
        raise SystemExit(
            f"--weights must be three comma-separated floats, got {spec!r}"
        ) from exc
    if len(parts) != 3:
        raise SystemExit(
            f"--weights must have 3 entries (A, S, C), got {len(parts)}"
        )
    total = sum(parts)
    if total <= 0:
        raise SystemExit(f"--weights must have a positive sum, got {total}")
    if abs(total - 1.0) > 1e-3:
        # Renormalise silently for the user's convenience
        parts = [p / total for p in parts]
    return (parts[0], parts[1], parts[2])


def _parse_formats(spec: str | None) -> tuple[str, ...]:
    if spec is None:
        return ("png", "pdf")
    parts = tuple(s.strip().lower() for s in spec.split(",") if s.strip())
    if not parts:
        raise SystemExit("--formats must be a non-empty comma-separated list")
    valid = {"png", "pdf", "svg", "eps", "jpg", "jpeg", "tif", "tiff"}
    bad = [p for p in parts if p not in valid]
    if bad:
        raise SystemExit(
            f"--formats: unsupported extension(s) {bad}; supported: {sorted(valid)}"
        )
    return parts


def _rank_or_die(
    cfg: ReactionConfig,
    df: pd.DataFrame,
    weights: tuple[float, float, float] | None,
    *,
    include_descriptor_scores: bool = True,
) -> pd.DataFrame:
    try:
        return ASCICalculator(cfg).rank(
            df, weights=weights, include_descriptor_scores=include_descriptor_scores
        )
    except (KeyError, ValueError) as exc:
        raise SystemExit(f"ranking failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def cmd_list_reactions(args: argparse.Namespace) -> int:
    pairs = list_reactions()
    print(f"{'Reaction':<8}  {'Pathway':<12}")
    print("-" * 22)
    for r, p in pairs:
        print(f"{r:<8}  {(p or '(default)'):<12}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    cfg = _load_config(args.reaction, args.pathway, None)
    title = f"{cfg.name}" + (f" ({cfg.pathway})" if cfg.pathway else "")
    bar = "=" * (len(title) + 8)
    print(f"{bar}\n=== {title} ===\n{bar}")
    print(f"U_eq           : {cfg.equilibrium_potential:+.3f} V vs RHE")
    if cfg.operating_conditions:
        print("Operating conditions:")
        for k, v in cfg.operating_conditions.items():
            print(f"  {k:<14} : {v}")
    print(f"Default weights: (A={cfg.default_weights[0]:.3f}, "
          f"S={cfg.default_weights[1]:.3f}, C={cfg.default_weights[2]:.3f})")
    if cfg.description:
        print(f"\n{cfg.description}")
    print()
    for pname in ("activity", "stability", "cost"):
        pillar = cfg.pillars[pname]
        print(f"--- {pname} pillar ---")
        weights_str = (
            ", ".join(f"{w:.2f}" for w in pillar.aggregator_weights)
            if pillar.aggregator_weights
            else "(equal)"
        )
        print(f"  aggregator   : {pillar.aggregator}  (weights: {weights_str})")
        for d in pillar.descriptors:
            print(f"  descriptor   : {d.name} [{d.units}]  via  {d.scoring}")
            print(f"      params   : {dict(d.params)}")
            if d.uncertainty_column:
                print(f"      σ column : {d.uncertainty_column}")
            for ref in d.references:
                print(f"      cite     : {ref}")
        for g in pillar.guards:
            print(f"  guard        : {g.name}  via  {g.scoring}")
            print(f"      params   : {dict(g.params)}")
        print()
    if cfg.references:
        print("Top-level references:")
        for ref in cfg.references:
            print(f"  - {ref}")
    print()
    print("Required dataframe columns: " + ", ".join(cfg.all_required_columns()))
    if cfg.all_uncertainty_columns():
        print(
            "Optional uncertainty columns (for sensitivity bootstrap): "
            + ", ".join(cfg.all_uncertainty_columns())
        )
    return 0


def cmd_dump_config(args: argparse.Namespace) -> int:
    cfg = _load_config(args.reaction, args.pathway, None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(cfg.to_yaml(), encoding="utf-8")
    label = cfg.name + (f"/{cfg.pathway}" if cfg.pathway else "")
    print(f"wrote {label} config to {args.output}")
    return 0


def cmd_rank(args: argparse.Namespace) -> int:
    cfg = _load_config(args.reaction, args.pathway, args.config)
    df = _read_input(args.input)
    weights = _parse_weights(args.weights)
    out = _rank_or_die(
        cfg, df, weights, include_descriptor_scores=args.include_descriptor_scores
    )
    _write_output(out, args.output)
    n_finite = int(out["ASCI_score"].notna().sum())
    print(
        f"wrote {len(out)} rows ({n_finite} ranked, "
        f"{len(out) - n_finite} NaN-scored) to {args.output}"
    )
    return 0


def cmd_sensitivity(args: argparse.Namespace) -> int:
    cfg = _load_config(args.reaction, args.pathway, args.config)
    df = _read_input(args.input)
    sa = SensitivityAnalyzer(ASCICalculator(cfg), df)
    if args.mode == "weights":
        out = sa.weight_bootstrap(
            n_samples=args.n, sigma=args.sigma, seed=args.seed
        )
    elif args.mode == "descriptor":
        try:
            out = sa.descriptor_uncertainty_bootstrap(
                n_samples=args.n, seed=args.seed
            )
        except ValueError as exc:
            raise SystemExit(f"descriptor bootstrap failed: {exc}") from exc
    else:  # pragma: no cover  (argparse guards this)
        raise SystemExit(f"unknown mode {args.mode!r}")
    _write_output(out, args.output)
    print(f"wrote sensitivity for {len(out)} candidates to {args.output}")
    return 0


def cmd_enrich_prices(args: argparse.Namespace) -> int:
    df = _read_input(args.input)
    try:
        out = enrich_dataframe(
            df,
            element_column=args.element_column,
            add_eu_crm=args.add_eu_crm,
        )
    except (KeyError, ValueError) as exc:
        raise SystemExit(f"enrich-prices failed: {exc}") from exc
    _write_output(out, args.output)
    print(
        f"wrote {len(out)} rows enriched with prices "
        f"(snapshot year {get_snapshot_year()}) to {args.output}"
    )
    return 0


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------


def cmd_figures(args: argparse.Namespace) -> int:
    cfg = _load_config(args.reaction, args.pathway, args.config)
    df = _read_input(args.input)
    weights = _parse_weights(args.weights)
    formats = _parse_formats(args.formats)
    ranked = _rank_or_die(cfg, df, weights, include_descriptor_scores=True)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        viz = ResultsVisualizer(ranked, cfg, n_top=args.n_top)
    except ValueError as exc:
        raise SystemExit(f"visualization aborted: {exc}") from exc

    written = viz.generate_publication_figures(
        out_dir, dpi=args.dpi, formats=formats, combined=not args.no_combined
    )
    for p in written:
        print(f"wrote {p}")

    if args.interactive:
        path = viz.interactive_3d(out_dir / "interactive_3d.html")
        if path is None:
            print(
                "note: --interactive requires the optional 'plotly' dependency "
                "(pip install plotly); skipping interactive HTML"
            )
        else:
            print(f"wrote {path}")

    print(f"figures written to {out_dir} ({len(written)} files)")
    return 0


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------


def cmd_analyze(args: argparse.Namespace) -> int:
    cfg = _load_config(args.reaction, args.pathway, args.config)
    df = _read_input(args.input)
    weights = _parse_weights(args.weights)
    ranked = _rank_or_die(cfg, df, weights, include_descriptor_scores=True)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    an = ResultsAnalyzer(ranked, cfg)

    summary_path = an.write_summary_json(out_dir / "summary.json")
    print(f"wrote {summary_path}")

    top_n_path = out_dir / f"top_{args.top_n}.csv"
    an.top_n(args.top_n).to_csv(top_n_path, index=False)
    print(f"wrote {top_n_path}")

    pareto = an.pareto_optimal()
    pareto_path = out_dir / "pareto_optimal.csv"
    pareto.to_csv(pareto_path, index=False)
    print(f"wrote {pareto_path} ({len(pareto)} non-dominated rows)")

    corr = an.correlation_matrix(method=args.correlation, include_descriptors=True)
    corr_path = out_dir / f"correlation_{args.correlation}.csv"
    corr.to_csv(corr_path)
    print(f"wrote {corr_path}")

    element_col = args.element_column or an.detect_element_column()
    if element_col is not None and element_col in ranked.columns:
        try:
            stats = an.element_statistics(element_column=element_col)
        except KeyError as exc:
            print(f"note: element statistics skipped - {exc}")
        else:
            stats_path = out_dir / "element_statistics.csv"
            stats.to_csv(stats_path)
            print(f"wrote {stats_path}")
    else:
        print(
            "note: element-grouping column not found; "
            "skipping element_statistics.csv (pass --element-column to override)"
        )

    if args.weight_scenarios:
        scen = an.compare_weight_scenarios(input_df=df)
        scen_path = out_dir / "weight_scenarios.csv"
        scen.to_csv(scen_path, index=False)
        print(f"wrote {scen_path}")

    print(f"analysis artefacts written to {out_dir}")
    return 0


# ---------------------------------------------------------------------------
# batch
# ---------------------------------------------------------------------------


def cmd_batch(args: argparse.Namespace) -> int:
    config_path = Path(args.config_path)
    if not config_path.is_file():
        raise SystemExit(f"batch config not found: {config_path}")
    try:
        results = run_batch(config_path)
    except (KeyError, ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        raise SystemExit(f"batch run failed: {exc}") from exc
    for r in results:
        marker = "OK " if r.n_finite > 0 else "??"
        top = f"top={r.top_label!r} ASCI={r.top_asci:.3f}" if r.n_finite > 0 else "(no finite ASCI)"
        print(f"  [{marker}] {r.label:<20s} {r.reaction:<8s} {top}")
    print(f"ran {len(results)} jobs; per-job outputs under each job's output dir")
    return 0


# ---------------------------------------------------------------------------
# examples
# ---------------------------------------------------------------------------


def _example_dataset(reaction: str) -> pd.DataFrame:
    """Hand-crafted candidate set for whichever example reaction is asked.

    These mirror the tutorial fixtures and exist purely to give a new user
    a runnable end-to-end demo without needing real DFT data.
    """
    rxn = reaction.upper()
    if rxn == "HER":
        return pd.DataFrame(
            {
                "name": ["Pt", "Pd", "Ni", "MoS2_edge", "Au", "Cu"],
                "element": ["Pt", "Pd", "Ni", "Mo", "Au", "Cu"],
                "dG_H": [-0.09, -0.18, -0.28, 0.06, 0.30, 0.10],
                "dG_H_sigma": [0.05, 0.06, 0.07, 0.10, 0.08, 0.06],
                "surface_energy": [2.49, 2.00, 2.45, 0.50, 1.51, 1.79],
                "dG_pbx_at_0V_pH0": [0.00, 0.00, 0.05, 0.00, 0.00, 0.00],
                "cost_USD_per_kg": [32_000.0, 50_000.0, 18.0, 200.0, 75_000.0, 9.0],
                "HHI": [6800, 6800, 1500, 4500, 1200, 1500],
            }
        )
    if rxn == "OER":
        # Acidic OER (PEM-electrolyzer relevant). Built-in OER/acid expects
        # bulk-Pourbaix at U=1.5 V, pH=0 and Cherevko S-number (log scale,
        # 1e3 < S < 1e7). Numbers below match the published spread:
        # IrO2 / RuO2 are stable + active; first-row TM oxides are
        # cheap but corrode in acid (high ΔG_pbx, low S).
        return pd.DataFrame(
            {
                "name": ["IrO2", "RuO2", "NiOOH", "Co3O4", "Fe-doped-NiOOH", "MnO2"],
                "element": ["Ir", "Ru", "Ni", "Co", "Fe", "Mn"],
                "dG_O_minus_dG_OH": [1.55, 1.45, 1.80, 1.95, 1.65, 2.10],
                "dG_O_minus_dG_OH_sigma": [0.10, 0.10, 0.15, 0.15, 0.15, 0.20],
                "eta_theo": [0.32, 0.22, 0.57, 0.72, 0.42, 0.87],
                "dG_pbx_at_1.5V_pH0": [0.00, 0.05, 0.40, 0.30, 0.35, 0.50],
                "S_number": [3.0e6, 5.0e5, 1.5e3, 2.0e3, 1.8e3, 1.0e3],
                "cost_USD_per_kg": [55_000.0, 14_000.0, 18.0, 30.0, 0.5, 1.5],
                "HHI": [6500, 5500, 1500, 5500, 1500, 1500],
                "is_us_critical_2025": [1, 0, 0, 1, 0, 1],
            }
        )
    if rxn == "ORR":
        return pd.DataFrame(
            {
                "name": ["Pt", "Pd", "Pt3Ni", "Pt3Co", "Au", "Ag"],
                "element": ["Pt", "Pd", "Pt", "Pt", "Au", "Ag"],
                "dG_OH": [0.86, 0.95, 0.92, 0.93, 0.40, 0.55],
                "dG_OH_sigma": [0.05, 0.05, 0.06, 0.06, 0.10, 0.10],
                "dG_pbx_at_0.85V_pH0": [0.00, 0.05, 0.05, 0.10, 0.00, 0.10],
                "cost_USD_per_kg": [32_000.0, 50_000.0, 28_000.0, 25_000.0, 75_000.0, 800.0],
                "HHI": [6800, 6800, 6500, 6300, 1200, 1500],
                "is_us_critical_2025": [1, 1, 1, 1, 0, 0],
            }
        )
    raise SystemExit(
        f"no built-in example dataset for reaction {reaction!r}; "
        f"available examples: HER, OER, ORR"
    )


def cmd_examples(args: argparse.Namespace) -> int:
    cfg = _load_config(args.reaction, args.pathway, None)
    df = _example_dataset(args.reaction)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_path = out_dir / f"{args.reaction.lower()}_input.csv"
    df.to_csv(df_path, index=False)
    print(f"wrote example input → {df_path}")

    ranked = _rank_or_die(cfg, df, weights=None, include_descriptor_scores=True)
    ranked_path = out_dir / f"{args.reaction.lower()}_ranked.csv"
    ranked.to_csv(ranked_path, index=False)
    print(f"wrote ranked output → {ranked_path}")

    an = ResultsAnalyzer(ranked, cfg)
    summary = out_dir / "summary.json"
    an.write_summary_json(summary)
    print(f"wrote summary → {summary}")

    if args.with_figures:
        try:
            viz = ResultsVisualizer(ranked, cfg)
            written = viz.generate_publication_figures(
                out_dir / "figures", dpi=300, formats=("png",)
            )
            print(f"wrote {len(written)} figures → {out_dir / 'figures'}")
        except (ImportError, ValueError) as exc:
            print(f"note: figures skipped - {exc}")

    finite = ranked["ASCI_score"].dropna()
    if len(finite) > 0:
        idx = int(finite.idxmax())
        top = ranked.loc[idx, "name"] if "name" in ranked.columns else f"row{idx}"
        print(
            f"\ntop catalyst for {cfg.name}"
            + (f" ({cfg.pathway})" if cfg.pathway else "")
            + f": {top}  ASCI = {ranked.loc[idx, 'ASCI_score']:.3f}"
        )
    print(f"\nexample artefacts in {out_dir}")
    return 0


# ---------------------------------------------------------------------------
# cite
# ---------------------------------------------------------------------------


_BIBTEX_SOFTWARE = """\
@software{Khossossi_ASCICat,
  author  = {Khossossi, Nabil},
  title   = {{ASCICat: Activity-Stability-Cost Integrated Catalyst Discovery}},
  year    = {2026},
  url     = {https://github.com/NabKh/ASCICat},
  version = {%s}
}
"""

_PLAIN_CITATION = (
    "Khossossi, N. (2026). ASCICat: Activity-Stability-Cost Integrated "
    "Catalyst Discovery (v%s) [software]. https://github.com/NabKh/ASCICat"
)


def cmd_cite(args: argparse.Namespace) -> int:
    if args.format == "bibtex":
        print(_BIBTEX_SOFTWARE % __version__)
    else:
        print(_PLAIN_CITATION % __version__)
    print(
        "\nFor the literature DOIs behind each built-in reaction default, "
        "inspect the descriptors at runtime:\n"
        "  cfg = get_default_config('OER', pathway='acid')\n"
        "  cfg.activity.descriptors[0].references"
    )
    return 0


# ---------------------------------------------------------------------------
# gui
# ---------------------------------------------------------------------------


def cmd_gui(args: argparse.Namespace) -> int:
    """Launch the desktop PyQt5 GUI in-process.

    The GUI shares every code path with the CLI / library, but adds
    the table view, a matplotlib plot canvas with twelve plot types,
    and a non-blocking sensitivity-bootstrap runner.
    """
    try:
        from ascicat.gui import launch_gui  # noqa: PLC0415 - defer Qt import
    except SystemExit as exc:
        # gui.py raises SystemExit on `import ascicat.gui` if PyQt5 is missing.
        raise SystemExit(str(exc)) from exc
    print(f"launching ASCICat {__version__} desktop GUI…")
    return launch_gui([])


# ---------------------------------------------------------------------------
# Argparse wiring
# ---------------------------------------------------------------------------


def _add_config_or_reaction(parser: argparse.ArgumentParser) -> None:
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--reaction",
        help="built-in reaction name (HER, OER, ORR, CO2RR, NRR; case-insensitive)",
    )
    src.add_argument(
        "--config", type=Path, help="path to a custom YAML config (see dump-config)"
    )
    parser.add_argument(
        "--pathway",
        default=None,
        help="reaction pathway (e.g. 'acid'/'alkaline' for OER, "
        "'CO'/'HCOOH'/'CH4'/'C2' for CO2RR)",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ascicat",
        description=(
            "ASCICat - Activity · Stability · Cost integrated catalyst "
            "discovery. Multi-objective catalyst screening with "
            "literature-grounded defaults."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--version", action="version", version=f"ascicat {__version__}"
    )
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    # list-reactions
    p_list = sub.add_parser(
        "list-reactions", help="list built-in reaction defaults"
    )
    p_list.set_defaults(func=cmd_list_reactions)

    # info
    p_info = sub.add_parser(
        "info", help="show a reaction's full config + citations"
    )
    p_info.add_argument(
        "reaction", help="reaction name (HER, OER, ORR, CO2RR, NRR)"
    )
    p_info.add_argument("--pathway", default=None)
    p_info.set_defaults(func=cmd_info)

    # dump-config
    p_dump = sub.add_parser(
        "dump-config",
        help="export a built-in reaction config to YAML for editing",
    )
    p_dump.add_argument("reaction")
    p_dump.add_argument("--pathway", default=None)
    p_dump.add_argument("-o", "--output", type=Path, required=True)
    p_dump.set_defaults(func=cmd_dump_config)

    # rank
    p_rank = sub.add_parser(
        "rank", help="rank catalysts in a CSV / Excel / JSON file"
    )
    _add_config_or_reaction(p_rank)
    p_rank.add_argument("-i", "--input", type=Path, required=True)
    p_rank.add_argument("-o", "--output", type=Path, required=True)
    p_rank.add_argument(
        "--weights",
        default=None,
        help="override pillar weights, e.g. '0.5,0.3,0.2' (renormalised)",
    )
    p_rank.add_argument(
        "--no-descriptor-scores",
        dest="include_descriptor_scores",
        action="store_false",
        help="omit per-descriptor and per-pillar score columns from output",
    )
    p_rank.set_defaults(include_descriptor_scores=True, func=cmd_rank)

    # sensitivity
    p_sens = sub.add_parser(
        "sensitivity",
        help="bootstrap rank distributions under weight or descriptor uncertainty",
    )
    _add_config_or_reaction(p_sens)
    p_sens.add_argument("-i", "--input", type=Path, required=True)
    p_sens.add_argument("-o", "--output", type=Path, required=True)
    p_sens.add_argument(
        "-n", "--n-samples", dest="n", type=int, default=1000,
        help="bootstrap iterations (default 1000)",
    )
    p_sens.add_argument(
        "--sigma", type=float, default=0.05,
        help="weight perturbation σ (only used in 'weights' mode; default 0.05)",
    )
    p_sens.add_argument(
        "--mode", choices=["weights", "descriptor"], default="weights"
    )
    p_sens.add_argument(
        "--seed", type=int, default=None,
        help="RNG seed for reproducible bootstraps",
    )
    p_sens.set_defaults(func=cmd_sensitivity)

    # enrich-prices
    p_en = sub.add_parser(
        "enrich-prices",
        help="add price / HHI / critical-mineral columns to a dataframe",
    )
    p_en.add_argument("-i", "--input", type=Path, required=True)
    p_en.add_argument("-o", "--output", type=Path, required=True)
    p_en.add_argument(
        "--element-column", default="element",
        help="dataframe column with element symbols (default: 'element')",
    )
    p_en.add_argument(
        "--add-eu-crm",
        action="store_true",
        help="also add the EU CRM 2023 binary flag column",
    )
    p_en.set_defaults(func=cmd_enrich_prices)

    # figures
    p_fig = sub.add_parser(
        "figures",
        help="render 4-panel figures from a candidate dataset",
    )
    _add_config_or_reaction(p_fig)
    p_fig.add_argument("-i", "--input", type=Path, required=True)
    p_fig.add_argument("-o", "--output", type=Path, required=True,
                       help="output directory for figure files")
    p_fig.add_argument("--weights", default=None,
                       help="override pillar weights, e.g. '0.5,0.3,0.2'")
    p_fig.add_argument("--formats", default="png,pdf",
                       help="comma-separated list (default: 'png,pdf'). "
                       "Supported: png, pdf, svg, eps, jpg, tif")
    p_fig.add_argument("--dpi", type=int, default=600,
                       help="raster DPI (default 600 for publication)")
    p_fig.add_argument("--n-top", type=int, default=10,
                       help="top-N catalysts to highlight (default 10)")
    p_fig.add_argument("--interactive", action="store_true",
                       help="also write a self-contained interactive 3D HTML "
                       "(requires plotly)")
    p_fig.add_argument("--no-combined", action="store_true",
                       help="skip the combined 4-panel figure (only render individual panels)")
    p_fig.set_defaults(func=cmd_figures)

    # analyze
    p_an = sub.add_parser(
        "analyze",
        help="post-ranking analysis - Pareto / correlations / element stats / summary",
    )
    _add_config_or_reaction(p_an)
    p_an.add_argument("-i", "--input", type=Path, required=True)
    p_an.add_argument("-o", "--output", type=Path, required=True,
                      help="output directory for analysis artefacts")
    p_an.add_argument("--weights", default=None,
                      help="override pillar weights")
    p_an.add_argument("--top-n", type=int, default=10,
                      help="size of top-N table (default 10)")
    p_an.add_argument("--correlation", choices=["pearson", "spearman"],
                      default="pearson",
                      help="correlation method (default 'pearson')")
    p_an.add_argument("--element-column", default=None,
                      help="grouping column for per-element statistics "
                      "(default: auto-detect 'element' / 'symbol' / 'catalyst')")
    p_an.add_argument("--weight-scenarios", action="store_true",
                      help="also write the standard 4-scenario weight comparison "
                      f"(scenarios: {[s[0] for s in DEFAULT_WEIGHT_SCENARIOS]})")
    p_an.set_defaults(func=cmd_analyze)

    # batch
    p_batch = sub.add_parser(
        "batch",
        help="run a JSON-driven multi-job ASCICat workflow",
    )
    p_batch.add_argument(
        "config_path",
        help="path to batch config JSON (see ascicat.batch module docstring)",
    )
    p_batch.set_defaults(func=cmd_batch)

    # examples
    p_ex = sub.add_parser(
        "examples",
        help="run a one-shot synthetic example to verify the install end-to-end",
    )
    p_ex.add_argument("--reaction", default="HER",
                      help="example reaction (HER, OER, ORR; default HER)")
    p_ex.add_argument("--pathway", default=None)
    p_ex.add_argument("-o", "--output", type=Path, default=Path("ascicat_example"),
                      help="output directory (default ./ascicat_example)")
    p_ex.add_argument("--with-figures", action="store_true",
                      help="also render the 4-panel publication figure set")
    p_ex.set_defaults(func=cmd_examples)

    # cite
    p_cite = sub.add_parser(
        "cite", help="print citation for the ASCICat software package"
    )
    p_cite.add_argument("--format", choices=["bibtex", "plain"], default="bibtex",
                        help="output format (default bibtex)")
    p_cite.set_defaults(func=cmd_cite)

    # gui
    p_gui = sub.add_parser(
        "gui", help="launch the desktop PyQt5 GUI"
    )
    p_gui.set_defaults(func=cmd_gui)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
