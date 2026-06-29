"""End-to-end tests for ``ascicat.cli`` - every subcommand on temp files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import warnings  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from ascicat.cli import build_parser, main  # noqa: E402


@pytest.fixture(autouse=True)
def _silence_mpl_warnings():
    """The pytest config promotes warnings to errors. Matplotlib's tight-layout
    and 3D scatter sometimes emit harmless UserWarnings; silence those so they
    don't poison the figures/examples/analyze CLI tests."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
        warnings.filterwarnings(
            "ignore", category=DeprecationWarning, module="matplotlib"
        )
        warnings.filterwarnings(
            "ignore", category=FutureWarning, module="matplotlib"
        )
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        yield


# ---------------------------------------------------------------------------
# Argparse construction
# ---------------------------------------------------------------------------


class TestParserConstruction:
    def test_parser_builds(self) -> None:
        parser = build_parser()
        # smoke: --version exits cleanly
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["--version"])
        assert exc.value.code == 0

    def test_no_subcommand_errors(self) -> None:
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args([])

    def test_unknown_subcommand_errors(self) -> None:
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["nope"])


# ---------------------------------------------------------------------------
# list-reactions
# ---------------------------------------------------------------------------


def test_list_reactions_prints_known_pairs(capsys: pytest.CaptureFixture) -> None:
    rc = main(["list-reactions"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "HER" in out
    assert "OER" in out
    assert "CO2RR" in out
    assert "NRR" in out


# ---------------------------------------------------------------------------
# info
# ---------------------------------------------------------------------------


def test_info_prints_oer_acid_with_citations(
    capsys: pytest.CaptureFixture,
) -> None:
    rc = main(["info", "OER", "--pathway", "acid"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "OER" in out
    assert "1.23" in out  # equilibrium potential
    assert "Man" in out  # Man-Rossmeisl 2011 citation
    assert "Geiger" in out or "Cherevko" in out  # S-number citation


def test_info_unknown_reaction(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["info", "NOTAREACTION"])
    assert exc.value.code != 0


# ---------------------------------------------------------------------------
# dump-config
# ---------------------------------------------------------------------------


def test_dump_config_writes_yaml(tmp_path: Path) -> None:
    out = tmp_path / "her.yaml"
    rc = main(["dump-config", "HER", "-o", str(out)])
    assert rc == 0
    assert out.is_file()
    text = out.read_text(encoding="utf-8")
    assert "name: HER" in text
    assert "activity:" in text
    # Round-trippable
    from ascicat.spec import ReactionConfig

    cfg = ReactionConfig.from_yaml(text)
    assert cfg.name == "HER"


# ---------------------------------------------------------------------------
# rank - with --reaction
# ---------------------------------------------------------------------------


@pytest.fixture
def her_input_csv(tmp_path: Path) -> Path:
    """legacy HER candidate dataframe."""
    df = pd.DataFrame(
        {
            "name": ["Pt", "Au", "Cu", "Fe"],
            "dG_H": [-0.05, 0.30, 0.10, -0.50],
            "surface_energy": [2.49, 1.51, 1.79, 2.42],
            "cost_USD_per_kg": [32_000.0, 60_000.0, 9.0, 0.5],
            "HHI": [5400, 600, 1100, 1500],
        }
    )
    p = tmp_path / "her.csv"
    df.to_csv(p, index=False)
    return p


def test_rank_with_reaction_writes_csv(
    her_input_csv: Path, tmp_path: Path
) -> None:
    out = tmp_path / "ranked.csv"
    rc = main(
        [
            "rank",
            "--reaction",
            "HER",
            "-i",
            str(her_input_csv),
            "-o",
            str(out),
        ]
    )
    assert rc == 0
    df = pd.read_csv(out)
    assert "ASCI_score" in df.columns
    assert "rank" in df.columns
    assert len(df) == 4


def test_rank_with_weight_override(
    her_input_csv: Path, tmp_path: Path
) -> None:
    out = tmp_path / "ranked.csv"
    rc = main(
        [
            "rank",
            "--reaction",
            "HER",
            "-i",
            str(her_input_csv),
            "-o",
            str(out),
            "--weights",
            "1.0,0.0,0.0",
        ]
    )
    assert rc == 0
    df = pd.read_csv(out)
    # all-activity weights → ASCI_score == S_activity
    pd.testing.assert_series_equal(
        df["ASCI_score"], df["S_activity"], check_names=False
    )


def test_rank_invalid_weights(
    her_input_csv: Path, tmp_path: Path
) -> None:
    out = tmp_path / "ranked.csv"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "rank",
                "--reaction",
                "HER",
                "-i",
                str(her_input_csv),
                "-o",
                str(out),
                "--weights",
                "not,real,floats",
            ]
        )
    assert exc.value.code != 0


def test_rank_no_descriptor_scores(
    her_input_csv: Path, tmp_path: Path
) -> None:
    out = tmp_path / "ranked.csv"
    rc = main(
        [
            "rank",
            "--reaction",
            "HER",
            "-i",
            str(her_input_csv),
            "-o",
            str(out),
            "--no-descriptor-scores",
        ]
    )
    assert rc == 0
    df = pd.read_csv(out)
    # no per-pillar columns
    assert "S_activity" not in df.columns
    assert "ASCI_score" in df.columns
    assert "rank" in df.columns


# ---------------------------------------------------------------------------
# rank - with --config (custom YAML)
# ---------------------------------------------------------------------------


def test_rank_with_custom_config(tmp_path: Path) -> None:
    # First dump-config to YAML, then rank against it
    cfg_path = tmp_path / "custom.yaml"
    main(["dump-config", "HER", "-o", str(cfg_path)])

    df = pd.DataFrame(
        {
            "name": ["A", "B"],
            "dG_H": [0.0, 0.5],
            "surface_energy": [1.0, 2.0],
            "cost_USD_per_kg": [10.0, 100.0],
            "HHI": [1000, 5000],
        }
    )
    in_path = tmp_path / "in.csv"
    df.to_csv(in_path, index=False)

    out_path = tmp_path / "out.csv"
    rc = main(
        [
            "rank",
            "--config",
            str(cfg_path),
            "-i",
            str(in_path),
            "-o",
            str(out_path),
        ]
    )
    assert rc == 0
    out_df = pd.read_csv(out_path)
    assert len(out_df) == 2
    # Catalyst A (ΔG_H = 0) should rank above B (ΔG_H = 0.5)
    assert out_df.loc[0, "rank"] < out_df.loc[1, "rank"]


def test_rank_missing_required_column(tmp_path: Path) -> None:
    df = pd.DataFrame({"name": ["A"], "dG_H": [0.0]})  # missing other cols
    in_path = tmp_path / "in.csv"
    df.to_csv(in_path, index=False)
    out_path = tmp_path / "out.csv"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "rank",
                "--reaction",
                "HER",
                "-i",
                str(in_path),
                "-o",
                str(out_path),
            ]
        )
    assert exc.value.code != 0


# ---------------------------------------------------------------------------
# sensitivity
# ---------------------------------------------------------------------------


def test_sensitivity_weights_mode(
    her_input_csv: Path, tmp_path: Path
) -> None:
    out = tmp_path / "sens.csv"
    rc = main(
        [
            "sensitivity",
            "--reaction",
            "HER",
            "-i",
            str(her_input_csv),
            "-o",
            str(out),
            "-n",
            "100",
            "--mode",
            "weights",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    df = pd.read_csv(out)
    assert "rank_median" in df.columns
    assert "rank_p5" in df.columns
    assert "rank_p95" in df.columns
    assert len(df) == 4


def test_sensitivity_descriptor_mode_no_sigma_columns_fails(
    her_input_csv: Path, tmp_path: Path
) -> None:
    """legacy/her config has no uncertainty columns → friendly error."""
    out = tmp_path / "sens.csv"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "sensitivity",
                "--reaction",
                "HER",
                "-i",
                str(her_input_csv),
                "-o",
                str(out),
                "-n",
                "10",
                "--mode",
                "descriptor",
            ]
        )
    assert exc.value.code != 0


# ---------------------------------------------------------------------------
# enrich-prices
# ---------------------------------------------------------------------------


def test_enrich_prices_adds_columns(tmp_path: Path) -> None:
    df = pd.DataFrame({"name": ["a", "b", "c"], "element": ["Pt", "Cu", "Fe"]})
    in_path = tmp_path / "in.csv"
    df.to_csv(in_path, index=False)
    out_path = tmp_path / "out.csv"
    rc = main(
        [
            "enrich-prices",
            "-i",
            str(in_path),
            "-o",
            str(out_path),
        ]
    )
    assert rc == 0
    out = pd.read_csv(out_path)
    assert "cost_USD_per_kg" in out.columns
    assert "HHI" in out.columns
    assert "is_us_critical_2025" in out.columns


def test_enrich_prices_missing_element_column_friendly_error(
    tmp_path: Path,
) -> None:
    df = pd.DataFrame({"name": ["a"], "wrong_col": ["Pt"]})
    in_path = tmp_path / "in.csv"
    df.to_csv(in_path, index=False)
    out_path = tmp_path / "out.csv"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "enrich-prices",
                "-i",
                str(in_path),
                "-o",
                str(out_path),
            ]
        )
    assert exc.value.code != 0


# ---------------------------------------------------------------------------
# I/O format detection
# ---------------------------------------------------------------------------


def test_unsupported_input_extension(tmp_path: Path) -> None:
    bad = tmp_path / "in.xyz"
    bad.write_text("garbage")
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "rank",
                "--reaction",
                "HER",
                "-i",
                str(bad),
                "-o",
                str(tmp_path / "out.csv"),
            ]
        )
    assert exc.value.code != 0


def test_tsv_round_trip(her_input_csv: Path, tmp_path: Path) -> None:
    """CSV → ranking → TSV output."""
    out_tsv = tmp_path / "ranked.tsv"
    rc = main(
        [
            "rank",
            "--reaction",
            "HER",
            "-i",
            str(her_input_csv),
            "-o",
            str(out_tsv),
        ]
    )
    assert rc == 0
    df = pd.read_csv(out_tsv, sep="\t")
    assert "ASCI_score" in df.columns
    assert len(df) == 4


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------


def _full_her_input_csv(tmp_path: Path) -> Path:
    """The HER built-in needs ΔG_pbx and HHI columns; this fixture provides
    a minimal but complete input for the `figures` and `analyze` subcommands."""
    df = pd.DataFrame(
        {
            "name": ["Pt", "Pd", "Ni", "MoS2_edge", "Au", "Cu"],
            "element": ["Pt", "Pd", "Ni", "Mo", "Au", "Cu"],
            "dG_H": [-0.09, -0.18, -0.28, 0.06, 0.30, 0.10],
            "surface_energy": [2.49, 2.00, 2.45, 0.50, 1.51, 1.79],
            "dG_pbx_at_0V_pH0": [0.00, 0.00, 0.05, 0.00, 0.00, 0.00],
            "cost_USD_per_kg": [32_000.0, 50_000.0, 18.0, 200.0, 75_000.0, 9.0],
            "HHI": [6800, 6800, 1500, 4500, 1200, 1500],
        }
    )
    p = tmp_path / "her_full.csv"
    df.to_csv(p, index=False)
    return p


def test_figures_writes_panels(tmp_path: Path) -> None:
    in_path = _full_her_input_csv(tmp_path)
    out_dir = tmp_path / "figs"
    rc = main(
        [
            "figures",
            "--reaction", "HER",
            "-i", str(in_path),
            "-o", str(out_dir),
            "--formats", "png",
            "--dpi", "120",
            "--n-top", "3",
        ]
    )
    assert rc == 0
    pngs = list(out_dir.glob("*.png"))
    # 4 panels + 1 combined = 5 PNGs
    assert len(pngs) >= 5
    for p in pngs:
        assert p.stat().st_size > 0


def test_figures_no_combined_flag(tmp_path: Path) -> None:
    in_path = _full_her_input_csv(tmp_path)
    out_dir = tmp_path / "figs2"
    rc = main(
        [
            "figures",
            "--reaction", "HER",
            "-i", str(in_path),
            "-o", str(out_dir),
            "--formats", "png",
            "--dpi", "120",
            "--no-combined",
        ]
    )
    assert rc == 0
    # Only 4 panels - no combined
    assert not (out_dir / "figure_combined.png").is_file()
    assert (out_dir / "panel_a_3d_pareto.png").is_file()


def test_figures_invalid_format_exits(tmp_path: Path) -> None:
    in_path = _full_her_input_csv(tmp_path)
    out_dir = tmp_path / "figs3"
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "figures",
                "--reaction", "HER",
                "-i", str(in_path),
                "-o", str(out_dir),
                "--formats", "tiff,nonsense",
            ]
        )
    assert exc.value.code != 0


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------


def test_analyze_writes_artefacts(tmp_path: Path) -> None:
    in_path = _full_her_input_csv(tmp_path)
    out_dir = tmp_path / "an"
    rc = main(
        [
            "analyze",
            "--reaction", "HER",
            "-i", str(in_path),
            "-o", str(out_dir),
            "--top-n", "5",
        ]
    )
    assert rc == 0
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "top_5.csv").is_file()
    assert (out_dir / "pareto_optimal.csv").is_file()
    assert (out_dir / "correlation_pearson.csv").is_file()
    # The fixture has 'name' (auto-detected) → element_statistics.csv written
    assert (out_dir / "element_statistics.csv").is_file()
    # Summary JSON is parseable
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["reaction"] == "HER"


def test_analyze_with_weight_scenarios(tmp_path: Path) -> None:
    in_path = _full_her_input_csv(tmp_path)
    out_dir = tmp_path / "an2"
    rc = main(
        [
            "analyze",
            "--reaction", "HER",
            "-i", str(in_path),
            "-o", str(out_dir),
            "--weight-scenarios",
        ]
    )
    assert rc == 0
    assert (out_dir / "weight_scenarios.csv").is_file()
    df = pd.read_csv(out_dir / "weight_scenarios.csv")
    assert "spearman_vs_baseline" in df.columns


def test_analyze_spearman(tmp_path: Path) -> None:
    in_path = _full_her_input_csv(tmp_path)
    out_dir = tmp_path / "an3"
    rc = main(
        [
            "analyze",
            "--reaction", "HER",
            "-i", str(in_path),
            "-o", str(out_dir),
            "--correlation", "spearman",
        ]
    )
    assert rc == 0
    assert (out_dir / "correlation_spearman.csv").is_file()
    assert not (out_dir / "correlation_pearson.csv").is_file()


# ---------------------------------------------------------------------------
# batch
# ---------------------------------------------------------------------------


def test_batch_runs_two_jobs(tmp_path: Path) -> None:
    in_path = _full_her_input_csv(tmp_path)
    out_dir = tmp_path / "batch_out"

    cfg = {
        "default_output_dir": str(out_dir),
        "default_weights": [0.4, 0.4, 0.2],
        "generate_analysis": True,
        "jobs": [
            {"label": "her_default", "reaction": "HER", "input": str(in_path)},
            {
                "label": "her_activity_focus",
                "reaction": "HER",
                "input": str(in_path),
                "weights": [0.7, 0.2, 0.1],
            },
        ],
    }
    cfg_path = tmp_path / "batch.json"
    cfg_path.write_text(json.dumps(cfg))

    rc = main(["batch", str(cfg_path)])
    assert rc == 0
    assert (out_dir / "batch_summary.csv").is_file()
    summary = pd.read_csv(out_dir / "batch_summary.csv")
    assert len(summary) == 2
    assert {"her_default", "her_activity_focus"} == set(summary["label"])


def test_batch_missing_config_exits(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["batch", str(tmp_path / "no.json")])
    assert exc.value.code != 0


def test_batch_invalid_config_exits(tmp_path: Path) -> None:
    p = tmp_path / "empty.json"
    p.write_text(json.dumps({"jobs": []}))
    with pytest.raises(SystemExit) as exc:
        main(["batch", str(p)])
    assert exc.value.code != 0


# ---------------------------------------------------------------------------
# examples
# ---------------------------------------------------------------------------


def test_examples_her_default(tmp_path: Path) -> None:
    out_dir = tmp_path / "ex"
    rc = main(["examples", "--reaction", "HER", "-o", str(out_dir)])
    assert rc == 0
    assert (out_dir / "her_input.csv").is_file()
    assert (out_dir / "her_ranked.csv").is_file()
    assert (out_dir / "summary.json").is_file()


def test_examples_with_figures(tmp_path: Path) -> None:
    out_dir = tmp_path / "ex2"
    rc = main(
        ["examples", "--reaction", "HER", "-o", str(out_dir), "--with-figures"]
    )
    assert rc == 0
    figs = list((out_dir / "figures").glob("*.png"))
    assert len(figs) >= 4


def test_examples_unknown_reaction_exits(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["examples", "--reaction", "MADE_UP", "-o", str(tmp_path / "ex3")])
    assert exc.value.code != 0


# ---------------------------------------------------------------------------
# cite
# ---------------------------------------------------------------------------


def test_cite_bibtex(capsys: pytest.CaptureFixture) -> None:
    rc = main(["cite"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "@software{Khossossi_ASCICat" in out
    assert "title" in out


def test_cite_plain(capsys: pytest.CaptureFixture) -> None:
    rc = main(["cite", "--format", "plain"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Khossossi" in out
    assert "@software" not in out
