"""Unit + integration tests for ``ascicat.viz``.

Strategy
--------
Use a non-interactive matplotlib backend (Agg) so the tests are headless-safe.
Run the full pipeline on the synthetic HER fixture, then exercise:

- ResultsVisualizer construction (validation of inputs)
- every individual panel renderer (returns a Figure or None when unplottable)
- the combined 4-panel plot
- generate_publication_figures writing PNG + PDF to a temp dir
- the diverse-3D sample falls back to "no sampling needed" for small data
- interactive_3d returns ``None`` cleanly when plotly is not installed
- module-level render_panel_set convenience function
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg", force=True)

import warnings  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from ascicat import ASCICalculator, get_default_config  # noqa: E402
from ascicat.viz import (  # noqa: E402
    PILLAR_COLORS,
    ResultsVisualizer,
    render_panel_set,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ranked_her(synthetic_her_dataset: pd.DataFrame) -> pd.DataFrame:
    cfg = get_default_config("HER")
    return ASCICalculator(cfg).rank(
        synthetic_her_dataset, include_descriptor_scores=True
    )


@pytest.fixture
def her_config():
    return get_default_config("HER")


# Matplotlib's tight_layout / 3D scatter sometimes emits UserWarning;
# silence those at module level so the suite's "warnings are errors"
# rule does not punish drawing perfectly fine plots.
@pytest.fixture(autouse=True)
def _silence_mpl_warnings():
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
# Construction / validation
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_basic_construction(self, ranked_her, her_config):
        viz = ResultsVisualizer(ranked_her, her_config)
        assert len(viz.df) == len(ranked_her)
        assert "_label" in viz.df.columns
        assert viz.is_sampled is False
        assert "S_activity" in viz.df.columns

    def test_rejects_non_dataframe(self, her_config):
        with pytest.raises(TypeError):
            ResultsVisualizer([1, 2, 3], her_config)  # type: ignore[arg-type]

    def test_rejects_non_config(self, ranked_her):
        with pytest.raises(TypeError):
            ResultsVisualizer(ranked_her, "not-a-config")  # type: ignore[arg-type]

    def test_missing_pillar_column_errors(self, ranked_her, her_config):
        bad = ranked_her.drop(columns=["S_activity"])
        with pytest.raises(KeyError):
            ResultsVisualizer(bad, her_config)

    def test_all_nan_asci_rejected(self, ranked_her, her_config):
        bad = ranked_her.copy()
        bad["ASCI_score"] = np.nan
        with pytest.raises(ValueError, match="finite ASCI"):
            ResultsVisualizer(bad, her_config)

    def test_pillar_colors_are_three(self):
        assert isinstance(PILLAR_COLORS, dict)
        # at minimum, activity / stability / cost mapped to colors
        assert len(PILLAR_COLORS) >= 3

    def test_n_top_clamped_to_at_least_one(self, ranked_her, her_config):
        viz = ResultsVisualizer(ranked_her, her_config, n_top=0)
        assert viz.n_top == 1


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


class TestSampling:
    def test_no_sampling_for_small_dataset(self, ranked_her, her_config):
        viz = ResultsVisualizer(ranked_her, her_config, n_samples=10_000)
        assert viz.is_sampled is False
        assert len(viz.df) == len(ranked_her)

    def test_sampling_for_large_dataset(self, her_config):
        # synthesise a 2000-row dataset by replicating + jittering the 6 HER rows
        rng = np.random.default_rng(7)
        base = ASCICalculator(her_config).rank(
            pd.DataFrame(
                {
                    "name": [f"row{i}" for i in range(2000)],
                    "dG_H": rng.uniform(-0.5, 0.6, 2000),
                    "surface_energy": rng.uniform(0.5, 3.5, 2000),
                    "dG_pbx_at_0V_pH0": rng.uniform(0.0, 0.4, 2000),
                    "cost_USD_per_kg": rng.uniform(1.0, 80_000.0, 2000),
                    "HHI": rng.uniform(500, 8000, 2000),
                }
            ),
            include_descriptor_scores=True,
        )
        viz = ResultsVisualizer(base, her_config, n_samples=300, seed=1)
        assert viz.is_sampled is True
        assert len(viz.df) == 300
        # full_df preserves the entire input
        assert len(viz.full_df) == 2000


# ---------------------------------------------------------------------------
# Panel renderers
# ---------------------------------------------------------------------------


class TestPanels:
    def test_3d_pareto_returns_figure(self, ranked_her, her_config):
        viz = ResultsVisualizer(ranked_her, her_config)
        fig = viz.plot_3d_pareto()
        assert fig is not None
        plt.close(fig)

    def test_volcano_returns_figure(self, ranked_her, her_config):
        viz = ResultsVisualizer(ranked_her, her_config)
        fig = viz.plot_volcano()
        assert fig is not None
        plt.close(fig)

    def test_asci_landscape_returns_figure(self, ranked_her, her_config):
        viz = ResultsVisualizer(ranked_her, her_config)
        fig = viz.plot_asci_landscape()
        assert fig is not None
        plt.close(fig)

    def test_top_performers_returns_figure(self, ranked_her, her_config):
        viz = ResultsVisualizer(ranked_her, her_config)
        fig = viz.plot_top_performers()
        assert fig is not None
        plt.close(fig)

    def test_combined_returns_figure(self, ranked_her, her_config):
        viz = ResultsVisualizer(ranked_her, her_config)
        fig = viz.plot_combined()
        assert fig is not None
        plt.close(fig)


# ---------------------------------------------------------------------------
# Publication-figure dispatch
# ---------------------------------------------------------------------------


def test_generate_publication_figures_writes_png_and_pdf(
    tmp_path, ranked_her, her_config
):
    viz = ResultsVisualizer(ranked_her, her_config)
    written = viz.generate_publication_figures(
        tmp_path, dpi=150, formats=("png", "pdf"), combined=True
    )
    # At least 4 panels × 2 formats + 2 combined files
    assert len(written) >= 4 * 2 + 2
    pngs = [p for p in written if p.suffix == ".png"]
    pdfs = [p for p in written if p.suffix == ".pdf"]
    assert pngs and pdfs
    for p in written:
        assert p.is_file()
        assert p.stat().st_size > 0


def test_generate_publication_figures_single_format(
    tmp_path, ranked_her, her_config
):
    viz = ResultsVisualizer(ranked_her, her_config)
    written = viz.generate_publication_figures(
        tmp_path, dpi=120, formats=("png",), combined=False
    )
    # 4 panels × 1 format, no combined
    assert len(written) == 4
    for p in written:
        assert p.suffix == ".png"


def test_render_panel_set_convenience(tmp_path, ranked_her, her_config):
    written = render_panel_set(
        ranked_her, her_config, tmp_path, dpi=120, formats=("png",), n_top=3
    )
    assert len(written) >= 4
    assert all(p.is_file() for p in written)


# ---------------------------------------------------------------------------
# interactive_3d (graceful when plotly missing)
# ---------------------------------------------------------------------------


def test_interactive_3d_either_html_or_none(tmp_path, ranked_her, her_config):
    viz = ResultsVisualizer(ranked_her, her_config)
    out = viz.interactive_3d(tmp_path / "interactive.html")
    if out is None:
        # plotly not installed - acceptable, must not have written anything
        assert not (tmp_path / "interactive.html").is_file()
    else:
        assert out.is_file()
        assert out.read_text(encoding="utf-8").strip() != ""
