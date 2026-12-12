"""Headless checks of the GUI weight handling.

G1: the weight sliders are initialised from ``ReactionConfig.default_weights``
whenever a built-in reaction or a YAML config is loaded, so the GUI ranks
with the same weights as the library.

G2: the Results tab and the Sensitivity tab use one weight set, the current
slider weights.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt5")
QtWidgets = pytest.importorskip("PyQt5.QtWidgets")

from ascicat import ASCICalculator, SensitivityAnalyzer  # noqa: E402
from ascicat.reactions import get_default_config  # noqa: E402

gui = pytest.importorskip("ascicat.gui")


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def her_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": ["Pt", "Pd", "Ni", "MoS2_edge", "Au", "Cu"],
            "dG_H": [-0.09, -0.18, -0.28, 0.06, 0.30, 0.10],
            "surface_energy": [2.49, 2.00, 2.45, 0.50, 1.51, 1.79],
            "cost_USD_per_kg": [32_000.0, 50_000.0, 18.0, 200.0, 75_000.0, 9.0],
            "HHI": [6800, 6800, 1500, 4500, 1200, 1500],
        }
    )


@pytest.fixture
def window(qapp, monkeypatch):
    # Never block on a modal dialog in a headless run.
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(
            QtWidgets.QMessageBox, kind,
            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Ok),
        )
    win = gui.ASCICatMainWindow()
    yield win
    win.close()
    win.deleteLater()


def _load_yaml(win, monkeypatch, path) -> None:
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getOpenFileName",
        staticmethod(lambda *a, **k: (str(path), "")),
    )
    win._on_load_yaml()


def _select_builtin(win, reaction: str, pathway: str | None) -> None:
    for i in range(win.reaction_combo.count()):
        if win.reaction_combo.itemData(i) == (reaction, pathway):
            win.reaction_combo.setCurrentIndex(i)
            return
    raise AssertionError(f"{reaction} ({pathway}) not in the reaction combo")


def _rank_in_gui(win, df: pd.DataFrame) -> pd.DataFrame:
    """Run the calculation exactly as the Run button does, synchronously."""
    win.df = df
    weights = win._current_weights()
    worker = gui.CalculationWorker(win._weighted_cfg(weights), df, weights)
    out: list[pd.DataFrame] = []
    worker.finished.connect(out.append)
    worker.run()
    win._on_calc_finished(out[0])
    return win.ranked


# ---------------------------------------------------------------------------
# G1 - sliders follow the loaded configuration
# ---------------------------------------------------------------------------


def test_builtin_reaction_sets_slider_weights(window) -> None:
    _select_builtin(window, "OER", "acid")
    expected = get_default_config("OER", "acid").default_weights
    assert expected != pytest.approx((1 / 3, 1 / 3, 1 / 3))  # a non-trivial case
    assert window._current_weights() == pytest.approx(expected, abs=1e-12)
    assert window.w_s_slider.value() == round(expected[1] * 100)


def test_yaml_sets_slider_weights_and_matches_library(
    window, monkeypatch, tmp_path, her_df
) -> None:
    cfg = get_default_config("HER", "acid").with_weights(0.55, 0.25, 0.20)
    path = tmp_path / "custom_her.yaml"
    path.write_text(cfg.to_yaml(), encoding="utf-8")
    _load_yaml(window, monkeypatch, path)

    assert window._current_weights() == pytest.approx((0.55, 0.25, 0.20), abs=1e-12)
    # G3: the selector shows the loaded custom config, not a stale built-in.
    assert window.reaction_combo.currentText().startswith("Custom: HER")

    ranked = _rank_in_gui(window, her_df)
    library = ASCICalculator(cfg).rank(her_df)
    assert ranked["ASCI_score"].max() == pytest.approx(
        library["ASCI_score"].max(), abs=1e-12
    )


def test_exact_config_weights_survive_slider_rounding(window, her_df) -> None:
    # 1/3 each cannot sit on a 0.01 slider grid; the GUI must still use 1/3.
    _select_builtin(window, "HER", "acid")
    cfg = get_default_config("HER", "acid")
    assert window._current_weights() == pytest.approx(cfg.default_weights, abs=1e-15)
    ranked = _rank_in_gui(window, her_df)
    library = ASCICalculator(cfg).rank(her_df)
    np.testing.assert_allclose(
        np.sort(ranked["ASCI_score"].to_numpy())[::-1],
        np.sort(library["ASCI_score"].to_numpy())[::-1],
        atol=1e-12,
    )


def test_moving_a_slider_overrides_config_weights(window) -> None:
    _select_builtin(window, "HER", "acid")
    window.w_a_slider.setValue(60)  # user edit: 0.60 / 0.33 / 0.33 -> renormalised
    w = window._current_weights()
    assert w == pytest.approx((0.60 / 1.26, 0.33 / 1.26, 0.33 / 1.26))
    window._reset_weights_to_config()
    assert window._current_weights() == pytest.approx((1 / 3, 1 / 3, 1 / 3), abs=1e-15)


# ---------------------------------------------------------------------------
# G2 - one weight set for Results and Sensitivity
# ---------------------------------------------------------------------------


def test_sensitivity_uses_the_slider_weights(window, her_df) -> None:
    _select_builtin(window, "HER", "acid")
    window._apply_weight_preset((0.50, 0.30, 0.20))
    ranked = _rank_in_gui(window, her_df)
    slider_w = window._current_weights()
    assert window.ranked_weights == pytest.approx(slider_w)

    worker = gui.SensitivityWorker(
        window._weighted_cfg(), her_df, "weights", n_samples=20, sigma=0.0, seed=1
    )
    out: list[pd.DataFrame] = []
    worker.finished.connect(out.append)
    worker.error.connect(lambda msg: pytest.fail(msg))
    worker.run()
    window._on_sens_finished(out[0])

    assert window.sensitivity_weights == pytest.approx(slider_w)
    # With sigma = 0 every bootstrap sample is evaluated at the slider
    # weights, so the bootstrap ASCI equals the Results-tab ASCI row by row.
    results_asci = ranked.sort_index()["ASCI_score"].to_numpy()
    np.testing.assert_allclose(
        window.sensitivity_df["ASCI_median"].to_numpy(), results_asci, atol=1e-12
    )
    # ...and differs from what the config's own (equal) weights would give.
    cfg_default = SensitivityAnalyzer(
        ASCICalculator(get_default_config("HER", "acid")), her_df
    ).weight_bootstrap(n_samples=5, sigma=0.0, seed=1)
    assert not np.allclose(cfg_default["ASCI_median"].to_numpy(), results_asci)
