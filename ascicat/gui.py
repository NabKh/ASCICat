"""ASCICat desktop GUI (PyQt5 + matplotlib).

Launched via the ``ascicat gui`` CLI shortcut or:

    python -m ascicat.gui

The GUI exposes the full ASCICat scoring + analysis + visualization pipeline
through five tabs:

    1. Data & Setup      - load a candidate CSV / Excel / JSON, pick a built-in
                           reaction (or a custom YAML config), set pillar weights
                           via sliders or presets.
    2. Calculate ASCI    - run the calculator in a background thread, show a
                           configuration summary and a progress bar; never
                           freezes the UI.
    3. Results           - top-N table with dynamic columns adapted to the
                           reaction's descriptors, headline statistics,
                           CSV export of the table or the full ranking.
    4. Visualization     - twelve plot types (4 publication panels + 4 pillar
                           trade-offs + 4 new ASCICat additions: Pareto subset,
                           correlation heatmap, per-element bar chart, weight-
                           sensitivity rank-confidence). Embedded matplotlib
                           toolbar; per-plot save and a one-click "export all".
    5. Sensitivity       - weight-perturbation bootstrap with rank percentile
                           bands; descriptor-σ bootstrap when σ columns are
                           present; scoring-range bootstrap for x_min / x_max
                           sensitivity.

The GUI is a presentation layer only - every numerical operation is delegated
to ``ASCICalculator`` / ``ResultsAnalyzer`` / ``ResultsVisualizer`` so the
science is identical to the CLI and the notebook tutorials.

PyQt5 is an optional dependency; install with ``pip install 'ascicat[gui]'``.
"""

from __future__ import annotations

import platform as _platform
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from PyQt5.QtCore import Qt, QThread, pyqtSignal
    from PyQt5.QtGui import QFont, QIcon, QPixmap
    from PyQt5.QtWidgets import (
        QAction,
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QDoubleSpinBox,
        QFileDialog,
        QFrame,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSlider,
        QSpinBox,
        QSplitter,
        QStatusBar,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QTextEdit,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:  # pragma: no cover  (gui extra not installed)
    raise SystemExit(
        "The ASCICat GUI requires PyQt5. Install with:\n"
        "    pip install 'ascicat[gui]'"
    ) from exc

import matplotlib

matplotlib.use("Qt5Agg", force=True)

import matplotlib.cm  # noqa: E402, F401
import matplotlib.colors  # noqa: E402, F401
import matplotlib.patches  # noqa: E402, F401
from matplotlib.backends.backend_qt5agg import (  # noqa: E402
    FigureCanvasQTAgg as FigureCanvas,
)
from matplotlib.backends.backend_qt5agg import (  # noqa: E402
    NavigationToolbar2QT as NavigationToolbar,
)
from matplotlib.figure import Figure  # noqa: E402

from ascicat import (  # noqa: E402
    DEFAULT_WEIGHT_SCENARIOS,
    PILLAR_COLORS,
    ASCICalculator,
    ReactionConfig,
    ResultsAnalyzer,
    ResultsVisualizer,
    SensitivityAnalyzer,
    __version__,
    get_default_config,
    list_reactions,
    select_batch,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MONO_FONT = (
    "Menlo" if _platform.system() == "Darwin"
    else "Consolas" if _platform.system() == "Windows"
    else "Monospace"
)

# Curated plot list. Names follow electrocatalysis literature
# conventions: Sabatier volcano, ternary projection, score space,
# iso-contours - what an experimentalist or computational catalysis
# researcher uses to discuss multi-objective screening results.
_ESSENTIAL_PLOTS = (
    "Activity-Stability-Cost score space (3D)",
    "Sabatier volcano (activity descriptor vs ranking)",
    "Top-N catalysts: activity / stability / cost contributions",
    "Pillar score distributions (S_A, S_S, S_C, ASCI)",
    "Activity-Stability-Cost ternary projection",
    "ASCI iso-contours in (activity descriptor, log-cost) plane",
)

# Kept for back-compat with internal dispatch logic that still maps
# old plot-type strings to render methods. Empty supporting set: the
# gallery and the dropdown only show the curated essentials.
_SUPPORTING_PLOTS: tuple[str, ...] = ()
_PLOT_TYPES = _ESSENTIAL_PLOTS + _SUPPORTING_PLOTS


# Periodic-table layout used by the element heatmap. Each entry is
# (symbol, period, group). Periods 1–7 plus lanthanides/actinides on rows 8–9.
_PERIODIC_TABLE_LAYOUT: tuple[tuple[str, int, int], ...] = (
    ("H", 1, 1), ("He", 1, 18),
    ("Li", 2, 1), ("Be", 2, 2),
    ("B", 2, 13), ("C", 2, 14), ("N", 2, 15), ("O", 2, 16), ("F", 2, 17), ("Ne", 2, 18),
    ("Na", 3, 1), ("Mg", 3, 2),
    ("Al", 3, 13), ("Si", 3, 14), ("P", 3, 15), ("S", 3, 16), ("Cl", 3, 17), ("Ar", 3, 18),
    ("K", 4, 1), ("Ca", 4, 2),
    ("Sc", 4, 3), ("Ti", 4, 4), ("V", 4, 5), ("Cr", 4, 6), ("Mn", 4, 7),
    ("Fe", 4, 8), ("Co", 4, 9), ("Ni", 4, 10), ("Cu", 4, 11), ("Zn", 4, 12),
    ("Ga", 4, 13), ("Ge", 4, 14), ("As", 4, 15), ("Se", 4, 16), ("Br", 4, 17), ("Kr", 4, 18),
    ("Rb", 5, 1), ("Sr", 5, 2),
    ("Y", 5, 3), ("Zr", 5, 4), ("Nb", 5, 5), ("Mo", 5, 6), ("Tc", 5, 7),
    ("Ru", 5, 8), ("Rh", 5, 9), ("Pd", 5, 10), ("Ag", 5, 11), ("Cd", 5, 12),
    ("In", 5, 13), ("Sn", 5, 14), ("Sb", 5, 15), ("Te", 5, 16), ("I", 5, 17), ("Xe", 5, 18),
    ("Cs", 6, 1), ("Ba", 6, 2),
    ("La", 8, 3), ("Ce", 8, 4), ("Pr", 8, 5), ("Nd", 8, 6), ("Pm", 8, 7),
    ("Sm", 8, 8), ("Eu", 8, 9), ("Gd", 8, 10), ("Tb", 8, 11), ("Dy", 8, 12),
    ("Ho", 8, 13), ("Er", 8, 14), ("Tm", 8, 15), ("Yb", 8, 16), ("Lu", 8, 17),
    ("Hf", 6, 4), ("Ta", 6, 5), ("W", 6, 6), ("Re", 6, 7),
    ("Os", 6, 8), ("Ir", 6, 9), ("Pt", 6, 10), ("Au", 6, 11), ("Hg", 6, 12),
    ("Tl", 6, 13), ("Pb", 6, 14), ("Bi", 6, 15), ("Po", 6, 16), ("At", 6, 17), ("Rn", 6, 18),
    ("Fr", 7, 1), ("Ra", 7, 2),
    ("Ac", 9, 3), ("Th", 9, 4), ("Pa", 9, 5), ("U", 9, 6),
)

_TABLE_READERS = {
    ".csv": lambda p: pd.read_csv(p),
    ".tsv": lambda p: pd.read_csv(p, sep="\t"),
    ".json": lambda p: pd.read_json(p),
    ".xlsx": lambda p: pd.read_excel(p),
    ".xls": lambda p: pd.read_excel(p),
}


# ---------------------------------------------------------------------------
# Matplotlib canvas
# ---------------------------------------------------------------------------


class AscicatNavigationToolbar(NavigationToolbar):
    """Matplotlib navigation toolbar extended with Fit / Zoom in / Zoom out
    buttons next to the standard Home / Pan / Zoom-rectangle / Save tools.

    These extra actions cover the common "fit to viewport", "zoom in",
    "zoom out" cases without forcing the user into matplotlib's
    rectangle-zoom mode. They live inside the same toolbar so the user
    has one obvious control surface.
    """

    def __init__(self, canvas, parent=None):
        super().__init__(canvas, parent)
        self.addSeparator()

        fit_action = QAction("Fit", self)
        fit_action.setToolTip("Reset the view and tighten the layout to the canvas.")
        fit_action.triggered.connect(self._asci_fit)
        self.addAction(fit_action)

        zin_action = QAction("Zoom +", self)
        zin_action.setToolTip("Zoom into the centre of every axes by 25%.")
        zin_action.triggered.connect(lambda: self._asci_zoom(1.25))
        self.addAction(zin_action)

        zout_action = QAction("Zoom −", self)
        zout_action.setToolTip("Zoom out by 25%.")
        zout_action.triggered.connect(lambda: self._asci_zoom(0.8))
        self.addAction(zout_action)

    def _asci_fit(self) -> None:
        try:
            self.home()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.canvas.fig.tight_layout()
        except Exception:  # noqa: BLE001
            pass
        self.canvas.draw_idle()

    def _asci_zoom(self, factor: float) -> None:
        for ax in self.canvas.fig.axes:
            try:
                xlim = ax.get_xlim()
                ylim = ax.get_ylim()
                cx = 0.5 * (xlim[0] + xlim[1])
                cy = 0.5 * (ylim[0] + ylim[1])
                half_x = 0.5 * (xlim[1] - xlim[0]) / factor
                half_y = 0.5 * (ylim[1] - ylim[0]) / factor
                ax.set_xlim(cx - half_x, cx + half_x)
                ax.set_ylim(cy - half_y, cy + half_y)
            except Exception:  # noqa: BLE001
                continue
        self.canvas.draw_idle()


class MplCanvas(FigureCanvas):
    """Matplotlib FigureCanvas that talks to Qt and exposes a single axes."""

    def __init__(self, parent=None, width: float = 10.0, height: float = 7.0,
                 dpi: int = 100) -> None:
        self.fig = Figure(figsize=(width, height), dpi=dpi, tight_layout=True)
        self.fig.patch.set_facecolor("white")
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        FigureCanvas.setSizePolicy(self, QSizePolicy.Expanding, QSizePolicy.Expanding)
        FigureCanvas.updateGeometry(self)


# ---------------------------------------------------------------------------
# Background calculation worker
# ---------------------------------------------------------------------------


class CalculationWorker(QThread):
    """Run the ASCICalculator in a background thread so the UI stays responsive.

    Emits ``progress(int, str)`` for percentage + status, ``finished(df)`` on
    success, ``error(str)`` on any unhandled exception.
    """

    progress = pyqtSignal(int, str)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(
        self,
        cfg: ReactionConfig,
        df: pd.DataFrame,
        weights: tuple[float, float, float] | None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.df = df
        self.weights = weights

    def run(self) -> None:
        try:
            self.progress.emit(10, "Validating dataframe…")
            calc = ASCICalculator(self.cfg)
            self.progress.emit(40, "Scoring descriptors and aggregating pillars…")
            ranked = calc.rank(
                self.df, weights=self.weights, include_descriptor_scores=True
            )
            self.progress.emit(90, "Sorting by ASCI…")
            ranked = ranked.sort_values("ASCI_score", ascending=False, kind="stable")
            self.progress.emit(100, "Complete.")
            self.finished.emit(ranked)
        except Exception:  # noqa: BLE001
            self.error.emit(traceback.format_exc())


class SensitivityWorker(QThread):
    """Run weight, descriptor, or scoring-range sensitivity bootstrap in a background thread."""

    progress = pyqtSignal(int, str)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(
        self,
        cfg: ReactionConfig,
        df: pd.DataFrame,
        mode: str,
        n_samples: int,
        sigma: float,
        seed: int,
        top_k: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.df = df
        self.mode = mode
        self.n_samples = int(n_samples)
        self.sigma = float(sigma)
        self.seed = int(seed)
        self.top_k = tuple(top_k)

    def run(self) -> None:
        try:
            self.progress.emit(10, f"Building bootstrap ({self.mode}, n={self.n_samples})…")
            calc = ASCICalculator(self.cfg)
            sa = SensitivityAnalyzer(calc, self.df)
            if self.mode == "weights":
                self.progress.emit(40, "Sampling weight perturbations…")
                out = sa.weight_bootstrap(
                    n_samples=self.n_samples, sigma=self.sigma, seed=self.seed,
                    top_k=self.top_k,
                )
            elif self.mode == "scoring_range":
                self.progress.emit(40, "Sampling scoring-range perturbations…")
                out = sa.scoring_range_bootstrap(
                    n_samples=self.n_samples, sigma=self.sigma, seed=self.seed,
                    top_k=self.top_k,
                )
            else:
                self.progress.emit(40, "Sampling descriptor σ perturbations…")
                out = sa.descriptor_uncertainty_bootstrap(
                    n_samples=self.n_samples, seed=self.seed, top_k=self.top_k
                )
            self.progress.emit(100, "Bootstrap complete.")
            self.finished.emit(out)
        except (ValueError, KeyError) as exc:
            # Expected, user-actionable problems (e.g. no σ columns): show the
            # message plainly rather than a traceback.
            self.error.emit(str(exc))
        except Exception:  # noqa: BLE001
            self.error.emit(traceback.format_exc())


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------


class ASCICatMainWindow(QMainWindow):
    """ASCICat desktop GUI top-level window."""

    def __init__(self) -> None:
        super().__init__()

        # ----- Application state -------------------------------------------
        self.df: pd.DataFrame | None = None
        self.df_path: Path | None = None
        self.cfg: ReactionConfig | None = None
        self.cfg_yaml_path: Path | None = None
        self.ranked: pd.DataFrame | None = None
        self.sensitivity_df: pd.DataFrame | None = None
        self.batch_df: pd.DataFrame | None = None
        self.calc_worker: CalculationWorker | None = None
        self.sens_worker: SensitivityWorker | None = None

        # ----- Window properties -------------------------------------------
        self.setWindowTitle(f"ASCICat {__version__}")
        self.resize(1180, 760)
        self.setMinimumSize(820, 560)
        logo_path = Path(__file__).with_name("assets") / "logo.png"
        if logo_path.is_file():
            self.setWindowIcon(QIcon(str(logo_path)))

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)

        # Header
        root.addWidget(self._build_header())

        # Tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_setup_tab(), "1 · Data && Setup")
        self.tabs.addTab(self._build_calc_tab(), "2 · Calculate ASCI")
        self.tabs.addTab(self._build_results_tab(), "3 · Results")
        self.tabs.addTab(self._build_viz_tab(), "4 · Visualization")
        self.tabs.addTab(self._build_sensitivity_tab(), "5 · Sensitivity")
        root.addWidget(self.tabs, 1)

        # Status bar + permanent progress bar
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready - load a candidate dataframe and pick a reaction.")
        self.status_progress = QProgressBar()
        self.status_progress.setMaximumWidth(220)
        self.status_progress.setVisible(False)
        self.statusBar().addPermanentWidget(self.status_progress)

        # Menu bar
        self._build_menu()

        # Stylesheet
        self._apply_stylesheet()

        # Initial state
        self._populate_reaction_combo()
        self._sync_weights_from_sliders()
        self._refresh_config_summary()

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------

    def _build_header(self) -> QWidget:
        box = QFrame()
        box.setStyleSheet(
            "QFrame { background-color: qlineargradient("
            "x1:0, y1:0, x2:1, y2:0, "
            "stop:0 #ffffff, stop:1 #F4F7FA); "
            "border: none; border-bottom: 2px solid #34495E; }"
        )
        box.setFixedHeight(64)
        outer = QHBoxLayout(box)
        outer.setContentsMargins(16, 8, 16, 8)
        outer.setSpacing(12)

        logo_path = Path(__file__).with_name("assets") / "logo.png"
        if logo_path.is_file():
            pix = QPixmap(str(logo_path))
            if not pix.isNull():
                pix = pix.scaledToHeight(40, Qt.SmoothTransformation)
                logo_label = QLabel()
                logo_label.setPixmap(pix)
                logo_label.setStyleSheet("background: transparent; border: none;")
                outer.addWidget(logo_label, 0, Qt.AlignVCenter)

        text_box = QVBoxLayout()
        text_box.setSpacing(0)
        title = QLabel("ASCICat")
        title.setStyleSheet(
            "color: #1a1a2a; font-size: 19px; font-weight: 700; "
            "letter-spacing: 1px; background: transparent; border: none;"
        )
        subtitle = QLabel(
            "Activity, Stability, Cost integrated catalyst discovery"
        )
        subtitle.setStyleSheet(
            "color: #555555; font-size: 11px; "
            "background: transparent; border: none;"
        )
        text_box.addWidget(title)
        text_box.addWidget(subtitle)
        outer.addLayout(text_box, 1)

        version_label = QLabel(f"v{__version__}")
        version_label.setStyleSheet(
            "color: #7A858E; font-size: 10px; font-weight: 500; "
            "background: transparent; border: none; "
            "padding: 2px 8px; border-radius: 3px;"
        )
        outer.addWidget(version_label, 0, Qt.AlignVCenter | Qt.AlignRight)
        return box

    # ------------------------------------------------------------------
    # Tab 1 - Data & Setup
    # ------------------------------------------------------------------

    def _build_setup_tab(self) -> QWidget:
        # Wrap the whole setup tab in a scroll area so the bottom
        # groups (descriptor thresholds, weights) are reachable on
        # small windows.
        outer = QWidget()
        outer_lay = QVBoxLayout(outer)
        outer_lay.setContentsMargins(0, 0, 0, 0)
        outer_lay.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)
        scroll.setWidget(tab)
        outer_lay.addWidget(scroll)

        # ---- Data loading -------------------------------------------------
        data_group = QGroupBox("Candidate dataframe")
        d_lay = QVBoxLayout(data_group)
        row = QHBoxLayout()
        self.file_label = QLabel("(no dataframe loaded)")
        self.file_label.setStyleSheet("color: #5B6770; font-style: italic;")
        row.addWidget(self.file_label, 1)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._on_load_data)
        row.addWidget(browse_btn)
        d_lay.addLayout(row)

        d_lay.addWidget(QLabel("Preview:"))
        self.data_preview = QTextEdit()
        self.data_preview.setReadOnly(True)
        self.data_preview.setMaximumHeight(150)
        self.data_preview.setPlaceholderText(
            "Load a CSV / TSV / JSON / Excel candidate dataframe."
        )
        self.data_preview.setFont(QFont(_MONO_FONT))
        d_lay.addWidget(self.data_preview)

        enrich_row = QHBoxLayout()
        enrich_btn = QPushButton("Enrich with cost / HHI / critical-mineral data")
        enrich_btn.setToolTip(
            "Add cost_USD_per_kg, HHI, and is_us_critical_2025 columns from "
            "ASCICat's bundled USGS data. Requires an 'element' column (case-sensitive "
            "symbol, e.g. 'Pt', 'Ni')."
        )
        enrich_btn.clicked.connect(self._on_enrich_data)
        enrich_row.addWidget(enrich_btn)
        enrich_row.addStretch(1)
        d_lay.addLayout(enrich_row)

        layout.addWidget(data_group)

        # ---- Reaction config ---------------------------------------------
        config_group = QGroupBox("Reaction configuration")
        c_lay = QGridLayout(config_group)

        c_lay.addWidget(QLabel("Built-in reaction:"), 0, 0)
        self.reaction_combo = QComboBox()
        self.reaction_combo.currentIndexChanged.connect(self._on_reaction_changed)
        c_lay.addWidget(self.reaction_combo, 0, 1, 1, 3)

        c_lay.addWidget(QLabel("- or load custom YAML:"), 1, 0)
        self.yaml_label = QLabel("(none)")
        self.yaml_label.setStyleSheet("color: #5B6770; font-style: italic;")
        c_lay.addWidget(self.yaml_label, 1, 1)
        yaml_btn = QPushButton("Load YAML…")
        yaml_btn.clicked.connect(self._on_load_yaml)
        c_lay.addWidget(yaml_btn, 1, 2)
        clear_yaml_btn = QPushButton("Clear")
        clear_yaml_btn.clicked.connect(self._on_clear_yaml)
        c_lay.addWidget(clear_yaml_btn, 1, 3)

        layout.addWidget(config_group)

        # ---- Descriptor parameters (literature defaults, user-tunable) ----
        descriptor_group = QGroupBox(
            "Descriptor thresholds (literature defaults, editable)"
        )
        d2_lay = QVBoxLayout(descriptor_group)
        info_label = QLabel(
            "Each descriptor's tunable parameters from the loaded reaction "
            "configuration. The current values shown are the literature "
            "defaults from the YAML; edit them to focus the ranking on a "
            "specific interval. Click 'Apply changes' to rebuild the config "
            "before Calculate, or 'Reset to literature default' to restore."
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("color: #5B6770; font-size: 11px;")
        d2_lay.addWidget(info_label)

        self.descriptor_param_container = QWidget()
        self.descriptor_param_layout = QVBoxLayout(self.descriptor_param_container)
        self.descriptor_param_layout.setContentsMargins(0, 4, 0, 4)
        self.descriptor_param_layout.setSpacing(8)
        d2_lay.addWidget(self.descriptor_param_container)

        # Per-descriptor spin widgets keyed by (pillar_name, descriptor_name, param_key).
        self.descriptor_param_widgets: dict[tuple[str, str, str], QDoubleSpinBox] = {}
        # Original literature defaults captured when the YAML / built-in is loaded.
        self.descriptor_param_defaults: dict[tuple[str, str, str], float] = {}

        descriptor_btn_row = QHBoxLayout()
        apply_descriptor_btn = QPushButton("Apply changes")
        apply_descriptor_btn.clicked.connect(self._on_apply_descriptor_params)
        descriptor_btn_row.addWidget(apply_descriptor_btn)
        reset_descriptor_btn = QPushButton("Reset to literature default")
        reset_descriptor_btn.setProperty("secondary", True)
        reset_descriptor_btn.clicked.connect(self._on_reset_descriptor_params)
        descriptor_btn_row.addWidget(reset_descriptor_btn)
        descriptor_btn_row.addStretch(1)
        d2_lay.addLayout(descriptor_btn_row)

        layout.addWidget(descriptor_group)

        # ---- Weights ------------------------------------------------------
        w_group = QGroupBox("Pillar weights - w_A · S_A + w_S · S_S + w_C · S_C")
        w_lay = QVBoxLayout(w_group)

        # Presets
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Presets:"))
        for label, weights in DEFAULT_WEIGHT_SCENARIOS:
            btn = QPushButton(f"{label}\n({weights[0]:.2f}, {weights[1]:.2f}, {weights[2]:.2f})")
            btn.clicked.connect(lambda _checked, w=weights: self._apply_weight_preset(w))
            preset_row.addWidget(btn)
        preset_row.addStretch(1)
        w_lay.addLayout(preset_row)

        # Sliders - create the sum label FIRST so the slider valueChanged
        # signal handler can update it during construction without raising
        # an AttributeError.
        slider_grid = QGridLayout()
        self.weight_sum_label = QLabel("Sum: 1.00 ✓")
        self.weight_sum_label.setStyleSheet("color: #2C7A4D; font-weight: bold;")
        self.w_a_slider, self.w_a_label = self._make_weight_slider(
            slider_grid, 0, "Activity (w_A)"
        )
        self.w_s_slider, self.w_s_label = self._make_weight_slider(
            slider_grid, 1, "Stability (w_S)"
        )
        self.w_c_slider, self.w_c_label = self._make_weight_slider(
            slider_grid, 2, "Cost (w_C)"
        )
        for s in (self.w_a_slider, self.w_s_slider, self.w_c_slider):
            s.valueChanged.connect(self._sync_weights_from_sliders)
        # Defaults: equal
        self.w_a_slider.setValue(33)
        self.w_s_slider.setValue(33)
        self.w_c_slider.setValue(34)
        slider_grid.addWidget(self.weight_sum_label, 3, 1)
        w_lay.addLayout(slider_grid)
        layout.addWidget(w_group)

        layout.addStretch(1)
        return outer

    def _make_weight_slider(
        self, grid: QGridLayout, row: int, label_text: str
    ) -> tuple[QSlider, QLabel]:
        grid.addWidget(QLabel(label_text), row, 0)
        slider = QSlider(Qt.Horizontal)
        slider.setMinimum(0)
        slider.setMaximum(100)
        slider.setValue(33)
        slider.setTickInterval(10)
        slider.setTickPosition(QSlider.TicksBelow)
        grid.addWidget(slider, row, 1)
        value_label = QLabel("0.33")
        value_label.setMinimumWidth(48)
        value_label.setAlignment(Qt.AlignCenter)
        grid.addWidget(value_label, row, 2)
        return slider, value_label

    # ------------------------------------------------------------------
    # Tab 2 - Calculate
    # ------------------------------------------------------------------

    def _build_calc_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        info = QGroupBox("Calculation pipeline")
        info_lay = QVBoxLayout(info)
        info_text = QLabel(
            "<b>ASCICat ranks each candidate via:</b><br>"
            "1. Score every descriptor on [0, 1] using its registered scoring function.<br>"
            "2. Aggregate descriptors into per-pillar scores (S_A, S_S, S_C) using "
            "the pillar's combination rule.<br>"
            "3. Multiply each pillar score by its binary guards (e.g. critical-mineral cap).<br>"
            "4. Combine the three pillar scores via the weighted-sum ASCI formula above.<br>"
            "5. Rank descending; rows with NaN inputs propagate to NaN ASCI and unranked."
            "<br><br>"
            "<b>Reproducibility:</b> the output dataframe carries every per-descriptor and "
            "per-pillar score column, so you can trace exactly why a catalyst "
            "landed where it did."
        )
        info_text.setWordWrap(True)
        info_lay.addWidget(info_text)
        layout.addWidget(info)

        summary = QGroupBox("Configuration summary")
        s_lay = QVBoxLayout(summary)
        self.config_summary = QTextEdit()
        self.config_summary.setReadOnly(True)
        self.config_summary.setFont(QFont(_MONO_FONT))
        s_lay.addWidget(self.config_summary)
        layout.addWidget(summary)

        # Run button
        self.run_button = QPushButton("Run calculation")
        self.run_button.setMinimumHeight(48)
        self.run_button.setStyleSheet(
            "QPushButton { background-color: #2C3E50; color: #ffffff; "
            "font-size: 15px; font-weight: 600; border-radius: 6px; "
            "padding: 10px 24px; letter-spacing: 0.5px; } "
            "QPushButton:hover  { background-color: #3D5468; } "
            "QPushButton:pressed { background-color: #1F2D3D; } "
            "QPushButton:disabled { background-color: #B0BEC5; color: #ECEFF1; }"
        )
        self.run_button.clicked.connect(self._on_run_calculation)
        layout.addWidget(self.run_button)

        # Progress
        progress_group = QGroupBox("Progress")
        p_lay = QVBoxLayout(progress_group)
        self.calc_progress = QProgressBar()
        self.calc_progress.setValue(0)
        p_lay.addWidget(self.calc_progress)
        self.calc_status = QLabel("Idle.")
        self.calc_status.setStyleSheet("color: #5B6770; font-style: italic;")
        p_lay.addWidget(self.calc_status)
        layout.addWidget(progress_group)

        layout.addStretch(1)
        return tab

    # ------------------------------------------------------------------
    # Tab 3 - Results
    # ------------------------------------------------------------------

    def _build_results_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        stats = QGroupBox("Headline statistics")
        st_lay = QVBoxLayout(stats)
        self.stats_label = QLabel("(no results yet - run a calculation)")
        self.stats_label.setTextFormat(Qt.RichText)
        st_lay.addWidget(self.stats_label)
        layout.addWidget(stats)

        table_group = QGroupBox("Top-N table")
        t_lay = QVBoxLayout(table_group)
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Show top:"))
        self.top_spin = QSpinBox()
        self.top_spin.setMinimum(1)
        self.top_spin.setMaximum(10_000)
        self.top_spin.setValue(10)
        self.top_spin.setSuffix(" catalysts")
        self.top_spin.valueChanged.connect(self._refresh_results_table)
        ctrl.addWidget(self.top_spin)
        ctrl.addStretch(1)
        export_top_btn = QPushButton("Export top-N CSV")
        export_top_btn.clicked.connect(self._on_export_top_n)
        ctrl.addWidget(export_top_btn)
        export_full_btn = QPushButton("Export full ranked CSV")
        export_full_btn.clicked.connect(self._on_export_full_ranking)
        ctrl.addWidget(export_full_btn)
        t_lay.addLayout(ctrl)

        # Diverse batch selection: what to synthesise next, not just the top n.
        batch_ctrl = QHBoxLayout()
        batch_ctrl.addWidget(QLabel("Batch select:"))
        self.batch_n_spin = QSpinBox()
        self.batch_n_spin.setRange(1, 10_000)
        self.batch_n_spin.setValue(5)
        self.batch_n_spin.setSuffix(" to make")
        batch_ctrl.addWidget(self.batch_n_spin)
        batch_ctrl.addWidget(QLabel("diversity λ:"))
        self.batch_lambda_spin = QDoubleSpinBox()
        self.batch_lambda_spin.setRange(0.0, 1.0)
        self.batch_lambda_spin.setSingleStep(0.1)
        self.batch_lambda_spin.setValue(0.5)
        self.batch_lambda_spin.setDecimals(2)
        self.batch_lambda_spin.setToolTip(
            "0 = pure top-n by score; 1 = maximally diverse within the "
            "high-scoring pool. Diversity is measured in pillar-score space."
        )
        batch_ctrl.addWidget(self.batch_lambda_spin)
        select_batch_btn = QPushButton("Select diverse batch")
        select_batch_btn.clicked.connect(self._on_select_batch)
        batch_ctrl.addWidget(select_batch_btn)
        export_batch_btn = QPushButton("Export batch CSV")
        export_batch_btn.clicked.connect(self._on_export_batch)
        batch_ctrl.addWidget(export_batch_btn)
        batch_ctrl.addStretch(1)
        t_lay.addLayout(batch_ctrl)

        self.results_table = QTableWidget()
        self.results_table.setAlternatingRowColors(True)
        self.results_table.setSortingEnabled(False)
        self.results_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents
        )
        t_lay.addWidget(self.results_table)
        layout.addWidget(table_group, 1)

        return tab

    # ------------------------------------------------------------------
    # Tab 4 - Visualization
    # ------------------------------------------------------------------

    def _build_viz_tab(self) -> QWidget:
        """Single-canvas visualization tab.

        Toolbar above the canvas is matplotlib's NavigationToolbar (Home,
        Back, Forward, Pan, Zoom rectangle, Configure subplots, Save).
        The custom row alongside the plot dropdown only adds *new*
        functionality:
          - "Crop to descriptor interval" - apply the user's edited
            x_min/x_max/x_star±sigma thresholds to the plot axes so we
            zoom into the active interval rather than the whole spectrum.
          - "Top-N labels" - number of catalysts whose names are drawn
            on the figure as text annotations.
          - "Export all" - save every essential plot as a PNG bundle.
        """
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Plot:"))
        self.plot_combo = QComboBox()
        for name in _ESSENTIAL_PLOTS:
            self.plot_combo.addItem(name)
        self.plot_combo.currentTextChanged.connect(self._on_plot_combo_changed)
        ctrl.addWidget(self.plot_combo, 1)

        self.crop_to_interval_chk = QCheckBox("Crop to descriptor interval")
        self.crop_to_interval_chk.setToolTip(
            "If checked, plots are zoomed to the user-edited descriptor "
            "thresholds (Tab 1) instead of the full data range."
        )
        self.crop_to_interval_chk.toggled.connect(lambda _: self._refresh_plot())
        ctrl.addWidget(self.crop_to_interval_chk)

        ctrl.addWidget(QLabel("Top-N labels:"))
        self.label_topn_spin = QSpinBox()
        self.label_topn_spin.setRange(0, 50)
        self.label_topn_spin.setValue(5)
        self.label_topn_spin.setFixedWidth(60)
        self.label_topn_spin.valueChanged.connect(lambda _: self._refresh_plot())
        ctrl.addWidget(self.label_topn_spin)

        interactive_btn = QPushButton("Open interactive 3D")
        interactive_btn.setProperty("secondary", True)
        interactive_btn.setToolTip(
            "Render the Activity-Stability-Cost score space as an interactive "
            "Plotly 3D scatter and open it in your default web browser. "
            "Native rotate, zoom, hover-tooltips and click-to-inspect work there."
        )
        interactive_btn.clicked.connect(self._on_open_interactive_3d)
        ctrl.addWidget(interactive_btn)

        save_btn = QPushButton("Save")
        save_btn.setProperty("secondary", True)
        save_btn.setToolTip(
            "Save the currently displayed figure (PNG / PDF / SVG / JPEG)."
        )
        save_btn.clicked.connect(self._on_save_plot)
        ctrl.addWidget(save_btn)

        export_all_btn = QPushButton("Export all")
        export_all_btn.setProperty("secondary", True)
        export_all_btn.setToolTip(
            "Render and save every plot type in the dropdown to a folder you pick."
        )
        export_all_btn.clicked.connect(self._on_export_all_panels)
        ctrl.addWidget(export_all_btn)
        layout.addLayout(ctrl)

        # Canvas inside a scroll area so an oversize figure can be
        # scrolled rather than cropped.
        self.canvas = MplCanvas(self, width=8.5, height=5.8, dpi=100)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumSize(640, 420)
        self.canvas.fig.patch.set_facecolor("#ffffff")
        self.toolbar = AscicatNavigationToolbar(self.canvas, self)

        ax = self.canvas.axes
        ax.clear()
        ax.text(
            0.5, 0.5,
            "Load a dataset and a config, then click Calculate.",
            ha="center", va="center", fontsize=11, color="#5B6770",
        )
        ax.set_axis_off()
        self.canvas.draw()

        layout.addWidget(self.toolbar)
        self._canvas_scroll = QScrollArea()
        self._canvas_scroll.setWidgetResizable(True)
        self._canvas_scroll.setWidget(self.canvas)
        self._canvas_scroll.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._canvas_scroll, 1)

        # Selected-catalyst inspector panel. Populated when the user
        # clicks a point on any scatter; shows material, ASCI, all pillar
        # scores and the descriptor values that were used.
        inspector = QGroupBox("Selected catalyst (click any point on the plot)")
        inspector.setMaximumHeight(140)
        ins_lay = QVBoxLayout(inspector)
        ins_lay.setContentsMargins(8, 8, 8, 8)
        self.click_info_text = QTextEdit()
        self.click_info_text.setReadOnly(True)
        self.click_info_text.setPlaceholderText(
            "No selection yet - click any point on the plot to see the catalyst's "
            "name, rank, ASCI score and per-pillar contributions."
        )
        self.click_info_text.setFont(QFont(_MONO_FONT))
        ins_lay.addWidget(self.click_info_text)
        layout.addWidget(inspector)

        # mplcursors is optional. Pick-event click handling is the
        # canonical interactive path; see _attach_click_picker.
        self._mpl_cursor = None
        self._pick_cid: int | None = None

        # Compatibility shim for code paths that still iterate viz_panels.
        self.viz_panels = {}
        return tab

    def _on_plot_combo_changed(self, text: str) -> None:
        """Switch the active plot when the user picks from the dropdown."""
        if not text:
            return
        self._refresh_plot()

    # ------------------------------------------------------------------
    # Tab 5 - Sensitivity
    # ------------------------------------------------------------------

    def _build_sensitivity_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        ctrl_group = QGroupBox("Bootstrap parameters")
        c_lay = QGridLayout(ctrl_group)

        c_lay.addWidget(QLabel("Mode:"), 0, 0)
        self.sens_mode_combo = QComboBox()
        self.sens_mode_combo.addItems([
            "weights (perturb pillar weights)",
            "descriptor (perturb descriptor σ)",
            "scoring ranges (perturb x_min / x_max)",
        ])
        self.sens_mode_combo.currentIndexChanged.connect(self._on_sens_mode_changed)
        c_lay.addWidget(self.sens_mode_combo, 0, 1)

        c_lay.addWidget(QLabel("Iterations (n):"), 0, 2)
        self.sens_n_spin = QSpinBox()
        self.sens_n_spin.setMinimum(50)
        self.sens_n_spin.setMaximum(20_000)
        self.sens_n_spin.setValue(500)
        c_lay.addWidget(self.sens_n_spin, 0, 3)

        self.sens_sigma_label = QLabel("Perturbation σ:")
        c_lay.addWidget(self.sens_sigma_label, 1, 0)
        self.sens_sigma_spin = QDoubleSpinBox()
        self.sens_sigma_spin.setRange(0.005, 0.5)
        self.sens_sigma_spin.setSingleStep(0.005)
        self.sens_sigma_spin.setValue(0.05)
        self.sens_sigma_spin.setDecimals(3)
        c_lay.addWidget(self.sens_sigma_spin, 1, 1)

        c_lay.addWidget(QLabel("Seed:"), 1, 2)
        self.sens_seed_spin = QSpinBox()
        self.sens_seed_spin.setMinimum(0)
        self.sens_seed_spin.setMaximum(2_000_000_000)
        self.sens_seed_spin.setValue(42)
        c_lay.addWidget(self.sens_seed_spin, 1, 3)

        c_lay.addWidget(QLabel("Top-k (comma-sep):"), 2, 0)
        self.sens_topk_edit = QLineEdit("5, 10")
        self.sens_topk_edit.setToolTip(
            "Report prob_top{k}: the fraction of bootstrap samples in which a "
            "catalyst ranks within the best k. Leave blank to omit."
        )
        c_lay.addWidget(self.sens_topk_edit, 2, 1, 1, 3)

        run_sens_btn = QPushButton("▶  Run bootstrap")
        run_sens_btn.clicked.connect(self._on_run_sensitivity)
        c_lay.addWidget(run_sens_btn, 3, 0, 1, 4)

        layout.addWidget(ctrl_group)

        # Status + table side-by-side with figure
        splitter = QSplitter(Qt.Vertical)

        upper = QWidget()
        u_lay = QVBoxLayout(upper)
        self.sens_status = QLabel("(idle - load a dataframe + pick a reaction first)")
        self.sens_status.setStyleSheet("color: #5B6770; font-style: italic;")
        u_lay.addWidget(self.sens_status)
        self.sens_progress = QProgressBar()
        u_lay.addWidget(self.sens_progress)

        self.sens_table = QTableWidget()
        self.sens_table.setAlternatingRowColors(True)
        self.sens_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents
        )
        u_lay.addWidget(self.sens_table, 1)

        export_sens_btn = QPushButton("Export sensitivity CSV")
        export_sens_btn.clicked.connect(self._on_export_sensitivity)
        u_lay.addWidget(export_sens_btn)

        splitter.addWidget(upper)

        # Optional plot of rank-confidence bands also rendered in viz tab
        layout.addWidget(splitter, 1)
        return tab

    # ------------------------------------------------------------------
    # Menu bar
    # ------------------------------------------------------------------

    def _build_menu(self) -> None:
        bar = self.menuBar()

        file_menu = bar.addMenu("&File")
        a_open_csv = QAction("Open candidate dataframe…", self)
        a_open_csv.setShortcut("Ctrl+O")
        a_open_csv.triggered.connect(self._on_load_data)
        file_menu.addAction(a_open_csv)
        a_open_yaml = QAction("Open custom config (YAML)…", self)
        a_open_yaml.setShortcut("Ctrl+Shift+O")
        a_open_yaml.triggered.connect(self._on_load_yaml)
        file_menu.addAction(a_open_yaml)
        file_menu.addSeparator()
        a_save = QAction("Save full ranking…", self)
        a_save.setShortcut("Ctrl+S")
        a_save.triggered.connect(self._on_export_full_ranking)
        file_menu.addAction(a_save)
        a_export_panels = QAction("Export every figure panel…", self)
        a_export_panels.triggered.connect(self._on_export_all_panels)
        file_menu.addAction(a_export_panels)
        file_menu.addSeparator()
        a_quit = QAction("Quit", self)
        a_quit.setShortcut("Ctrl+Q")
        a_quit.triggered.connect(self.close)
        file_menu.addAction(a_quit)

        run_menu = bar.addMenu("&Run")
        a_run = QAction("Run calculation", self)
        a_run.setShortcut("Ctrl+R")
        a_run.triggered.connect(self._on_run_calculation)
        run_menu.addAction(a_run)
        a_sens = QAction("Run sensitivity bootstrap", self)
        a_sens.setShortcut("Ctrl+B")
        a_sens.triggered.connect(self._on_run_sensitivity)
        run_menu.addAction(a_sens)

        help_menu = bar.addMenu("&Help")
        a_about = QAction("About ASCICat", self)
        a_about.triggered.connect(self._on_about)
        help_menu.addAction(a_about)
        a_cite = QAction("Citation (BibTeX)", self)
        a_cite.triggered.connect(self._on_cite)
        help_menu.addAction(a_cite)

    def _apply_stylesheet(self) -> None:
        # Same structure as the original ASCICat GUI: light-gray window,
        # white panel groups with soft borders, weight sliders, big primary
        # buttons. Color story is charcoal + warm gray (no blue).
        self.setStyleSheet(
            """
            QMainWindow, QDialog { background-color: #ECEFF1; }
            QWidget { color: #2C3338; font-family: "Helvetica Neue",
                "Arial"; font-size: 13px; }
            QGroupBox {
                background-color: #ffffff;
                border: 1px solid #D0D4D8;
                border-radius: 8px;
                margin-top: 16px;
                padding: 14px 12px 12px 12px;
                font-weight: 600;
                font-size: 13px;
                color: #2C3338;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 12px;
                padding: 2px 8px;
                color: #34495E;
                background-color: #ECEFF1;
                border-radius: 3px;
            }
            QLabel { background: transparent; color: #2C3338; }
            QPushButton {
                background-color: #34495E;
                color: #ffffff;
                border: none;
                padding: 8px 18px;
                border-radius: 5px;
                font-weight: 600;
                min-width: 90px;
            }
            QPushButton:hover  { background-color: #4A5F7A; }
            QPushButton:pressed { background-color: #2C3E50; }
            QPushButton:disabled { background-color: #B0BEC5; color: #ECEFF1; }
            QPushButton[secondary="true"] {
                background-color: #ffffff;
                color: #34495E;
                border: 1px solid #C0C6CC;
            }
            QPushButton[secondary="true"]:hover {
                background-color: #F0F3F6;
                border-color: #34495E;
                color: #2C3338;
            }
            QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QTextEdit {
                background-color: #ffffff;
                border: 1px solid #C0C6CC;
                border-radius: 5px;
                padding: 6px 10px;
                color: #2C3338;
                selection-background-color: #34495E;
                selection-color: #ffffff;
            }
            QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
                border-color: #34495E;
                border-width: 2px;
            }
            QComboBox::drop-down { border: none; width: 22px; }
            QTabWidget::pane {
                border: 1px solid #BFC4C9;
                background-color: #ffffff;
                top: -1px;
                border-radius: 4px;
            }
            QTabBar::tab {
                background-color: #E8EBEE;
                color: #5B6770;
                padding: 9px 24px;
                border: 1px solid #BFC4C9;
                border-bottom: none;
                margin-right: 2px;
                font-weight: 500;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
            }
            QTabBar::tab:selected {
                background-color: #ffffff;
                color: #2C3338;
                border-bottom: 3px solid #34495E;
                font-weight: 600;
            }
            QTabBar::tab:hover:!selected {
                color: #2C3338;
                background-color: #F0F2F4;
            }
            QTableWidget {
                background-color: #ffffff;
                alternate-background-color: #F5F7F9;
                gridline-color: #E4E8EC;
                border: 1px solid #D0D4D8;
                border-radius: 4px;
                selection-background-color: #D5DEE5;
                selection-color: #2C3338;
            }
            QHeaderView::section {
                background-color: #E8EBEE;
                color: #2C3338;
                padding: 7px 10px;
                border: none;
                border-right: 1px solid #D0D4D8;
                border-bottom: 2px solid #34495E;
                font-weight: 600;
            }
            QSlider::groove:horizontal {
                height: 6px;
                background: #D5DBE0;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #4A6278, stop:1 #2C3E50);
                width: 18px;
                margin: -6px 0;
                border-radius: 9px;
                border: 1px solid #263545;
            }
            QSlider::handle:horizontal:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #5A7A98, stop:1 #34495E);
            }
            QSlider::sub-page:horizontal { background: #607D8B; border-radius: 3px; }
            QProgressBar {
                border: 1px solid #C0C6CC;
                border-radius: 5px;
                background: #F5F7F9;
                text-align: center;
                color: #2C3338;
                font-weight: 600;
                min-height: 18px;
            }
            QProgressBar::chunk {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #4CAF50, stop:1 #66BB6A);
                border-radius: 4px;
            }
            QStatusBar {
                background-color: #E8EBEE;
                border-top: 2px solid #D0D4D8;
                color: #5B6770;
                font-size: 12px;
                padding: 2px 8px;
            }
            QMenuBar { background-color: #ffffff; border-bottom: 1px solid #BFC4C9; }
            QMenuBar::item { padding: 6px 12px; }
            QMenuBar::item:selected { background-color: #ECEFF1; }
            QMenu { background-color: #ffffff; border: 1px solid #BFC4C9; padding: 4px 0; }
            QMenu::item { padding: 6px 24px; }
            QMenu::item:selected { background-color: #ECEFF1; }
            QScrollBar:vertical {
                background: #ECEFF1;
                width: 12px;
                border: none;
            }
            QScrollBar::handle:vertical {
                background: #B0BEC5;
                border-radius: 5px;
                min-height: 24px;
            }
            QScrollBar::handle:vertical:hover { background: #34495E; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
            QScrollArea { border: none; background: transparent; }
            QFrame[panel="true"] {
                background-color: #ffffff;
                border: 1px solid #BFC4C9;
                border-radius: 4px;
            }
            QCheckBox { background: transparent; }
            QCheckBox::indicator {
                width: 14px; height: 14px;
                border: 1px solid #B0BEC5; background: #ffffff;
                border-radius: 3px;
            }
            QCheckBox::indicator:checked { background: #34495E; border-color: #34495E; }
            """
        )

    # ==================================================================
    # Reaction & weight handling
    # ==================================================================

    def _populate_reaction_combo(self) -> None:
        self.reaction_combo.blockSignals(True)
        self.reaction_combo.clear()
        for reaction, pathway in list_reactions():
            label = f"{reaction}" + (f" ({pathway})" if pathway else "")
            self.reaction_combo.addItem(label, userData=(reaction, pathway))
        self.reaction_combo.blockSignals(False)
        self.reaction_combo.setCurrentIndex(0)
        self._on_reaction_changed(0)

    def _on_reaction_changed(self, index: int) -> None:
        if self.cfg_yaml_path is not None:
            return  # YAML overrides built-in
        data = self.reaction_combo.itemData(index)
        if data is None:
            return
        reaction, pathway = data
        try:
            self.cfg = get_default_config(reaction, pathway)
        except KeyError as exc:
            QMessageBox.critical(self, "Reaction not found", str(exc))
            self.cfg = None
        if hasattr(self, "descriptor_param_defaults"):
            self.descriptor_param_defaults.clear()
        self._refresh_config_summary()

    def _on_load_yaml(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load custom reaction YAML", "", "YAML files (*.yaml *.yml);;All files (*)"
        )
        if not path:
            return
        try:
            cfg = ReactionConfig.from_yaml(Path(path).read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Invalid YAML", f"Could not parse {path}\n\n{exc}")
            return
        self.cfg = cfg
        self.cfg_yaml_path = Path(path)
        self.yaml_label.setText(self.cfg_yaml_path.name)
        self.yaml_label.setStyleSheet("color: #b85c00; font-weight: 600;")
        # Fresh config: forget previous literature-default snapshot so the
        # new YAML's params become the new "reset target".
        if hasattr(self, "descriptor_param_defaults"):
            self.descriptor_param_defaults.clear()
        self._refresh_config_summary()
        self.statusBar().showMessage(f"Loaded YAML config: {self.cfg_yaml_path.name}", 4000)

    def _on_clear_yaml(self) -> None:
        self.cfg_yaml_path = None
        self.yaml_label.setText("(none)")
        self.yaml_label.setStyleSheet("color: #5B6770; font-style: italic;")
        if hasattr(self, "descriptor_param_defaults"):
            self.descriptor_param_defaults.clear()
        self._on_reaction_changed(self.reaction_combo.currentIndex())

    # ------------------------------------------------------------------
    # Descriptor parameter editor (literature defaults, user-tunable)
    # ------------------------------------------------------------------

    def _populate_descriptor_params(self) -> None:
        """Rebuild the descriptor-parameter editor from ``self.cfg``.

        ``descriptor_param_defaults`` is preserved across rebuilds so that
        Apply -> Reset returns to the literature default loaded from the
        original YAML, not to the user's last edit. Defaults are cleared
        only when a fresh YAML / built-in reaction is loaded (see
        ``_capture_literature_defaults``).
        """
        # Clear previous widgets only.
        while self.descriptor_param_layout.count():
            item = self.descriptor_param_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.descriptor_param_widgets.clear()

        if self.cfg is None:
            placeholder = QLabel(
                "(load a built-in reaction or a custom YAML to see "
                "tunable descriptor parameters)"
            )
            placeholder.setStyleSheet("color: #5B6770; font-style: italic;")
            self.descriptor_param_layout.addWidget(placeholder)
            return

        for pillar_name in ("activity", "stability", "cost"):
            pillar = self.cfg.pillars.get(pillar_name)
            if pillar is None:
                continue
            for d in pillar.descriptors:
                if not d.params:
                    continue
                row = QFrame()
                row.setStyleSheet(
                    "QFrame { background-color: #F7F8FA; "
                    "border: 1px solid #BFC4C9; border-radius: 4px; }"
                )
                row_lay = QGridLayout(row)
                row_lay.setContentsMargins(10, 8, 10, 8)
                row_lay.setHorizontalSpacing(12)

                title = QLabel(
                    f"<b>{pillar_name}</b> &middot; <code>{d.name}</code> "
                    f"<span style='color: #5B6770;'>({d.scoring})</span>"
                )
                title.setTextFormat(Qt.RichText)
                title.setStyleSheet(
                    "background: transparent; border: none; color: #2C3338;"
                )
                row_lay.addWidget(title, 0, 0, 1, 4)

                col = 0
                r = 1
                for key, value in d.params.items():
                    if not isinstance(value, int | float):
                        continue
                    # Capture literature default ONLY if not already captured
                    # (so Apply -> Reset returns to the YAML's value, not the edit).
                    self.descriptor_param_defaults.setdefault(
                        (pillar_name, d.name, key), float(value)
                    )

                    label = QLabel(f"{key}:")
                    label.setStyleSheet(
                        "background: transparent; border: none; color: #5B6770;"
                    )
                    spin = QDoubleSpinBox()
                    spin.setDecimals(4)
                    span = max(abs(float(value)), 1.0)
                    spin.setRange(-1e6, 1e6)
                    spin.setSingleStep(round(0.05 * span, 4))
                    spin.setValue(float(value))
                    spin.setMinimumWidth(110)
                    spin.setToolTip(
                        f"Literature default: {value:g}\n"
                        "Edit to narrow or shift the active interval; "
                        "click 'Apply changes' to commit."
                    )
                    self.descriptor_param_widgets[(pillar_name, d.name, key)] = spin

                    row_lay.addWidget(label, r, 2 * col)
                    row_lay.addWidget(spin, r, 2 * col + 1)
                    col += 1
                    if col >= 2:
                        col = 0
                        r += 1
                self.descriptor_param_layout.addWidget(row)

        if not self.descriptor_param_widgets:
            placeholder = QLabel(
                "(this reaction's descriptors expose no numeric parameters)"
            )
            placeholder.setStyleSheet("color: #5B6770; font-style: italic;")
            self.descriptor_param_layout.addWidget(placeholder)

    def _on_apply_descriptor_params(self) -> None:
        """Rebuild ``self.cfg`` so that the user-edited params take effect."""
        if self.cfg is None or not self.descriptor_param_widgets:
            return
        from dataclasses import replace as _replace

        from ascicat import PillarSpec

        new_pillars = {}
        for pillar_name, pillar in self.cfg.pillars.items():
            new_descriptors = []
            for d in pillar.descriptors:
                new_params = dict(d.params)
                for key in d.params:
                    spin = self.descriptor_param_widgets.get(
                        (pillar_name, d.name, key)
                    )
                    if spin is not None:
                        new_params[key] = float(spin.value())
                new_descriptors.append(_replace(d, params=new_params))
            new_pillars[pillar_name] = PillarSpec(
                name=pillar.name,
                descriptors=tuple(new_descriptors),
                aggregator=pillar.aggregator,
                aggregator_weights=pillar.aggregator_weights,
                guards=pillar.guards,
            )
        self.cfg = _replace(self.cfg, pillars=new_pillars)
        self.statusBar().showMessage(
            "Descriptor parameters updated. Click Calculate to re-rank.", 5000
        )
        self._refresh_config_summary()

    def _on_reset_descriptor_params(self) -> None:
        """Restore every descriptor parameter to its loaded literature default."""
        for key, default_value in self.descriptor_param_defaults.items():
            spin = self.descriptor_param_widgets.get(key)
            if spin is not None:
                spin.blockSignals(True)
                spin.setValue(default_value)
                spin.blockSignals(False)
        self._on_apply_descriptor_params()

    def _apply_weight_preset(self, weights: tuple[float, float, float]) -> None:
        self.w_a_slider.blockSignals(True)
        self.w_s_slider.blockSignals(True)
        self.w_c_slider.blockSignals(True)
        self.w_a_slider.setValue(int(round(weights[0] * 100)))
        self.w_s_slider.setValue(int(round(weights[1] * 100)))
        self.w_c_slider.setValue(int(round(weights[2] * 100)))
        self.w_a_slider.blockSignals(False)
        self.w_s_slider.blockSignals(False)
        self.w_c_slider.blockSignals(False)
        self._sync_weights_from_sliders()

    def _sync_weights_from_sliders(self) -> None:
        # Guarded - sliders may emit valueChanged during construction, before
        # the labels and the calc-tab summary widget exist.
        for attr in ("w_a_slider", "w_s_slider", "w_c_slider", "w_a_label",
                    "w_s_label", "w_c_label", "weight_sum_label"):
            if not hasattr(self, attr):
                return
        w_a = self.w_a_slider.value() / 100.0
        w_s = self.w_s_slider.value() / 100.0
        w_c = self.w_c_slider.value() / 100.0
        self.w_a_label.setText(f"{w_a:.2f}")
        self.w_s_label.setText(f"{w_s:.2f}")
        self.w_c_label.setText(f"{w_c:.2f}")
        total = w_a + w_s + w_c
        if abs(total - 1.0) <= 0.01:
            self.weight_sum_label.setText(f"Sum: {total:.2f} ✓")
            self.weight_sum_label.setStyleSheet("color: #2C7A4D; font-weight: bold;")
        else:
            self.weight_sum_label.setText(
                f"Sum: {total:.2f}  (will be renormalised at calculation time)"
            )
            self.weight_sum_label.setStyleSheet("color: #B85C00; font-weight: bold;")
        if hasattr(self, "config_summary"):
            self._refresh_config_summary()

    def _current_weights(self) -> tuple[float, float, float]:
        w_a = self.w_a_slider.value() / 100.0
        w_s = self.w_s_slider.value() / 100.0
        w_c = self.w_c_slider.value() / 100.0
        total = w_a + w_s + w_c
        if total <= 0:
            return (1 / 3, 1 / 3, 1 / 3)
        return (w_a / total, w_s / total, w_c / total)

    def _refresh_config_summary(self) -> None:
        # Repopulate the descriptor-parameter group whenever the config changes.
        if hasattr(self, "descriptor_param_layout"):
            self._populate_descriptor_params()
        if not hasattr(self, "config_summary"):
            return  # called during construction before tab 2 was built
        if self.cfg is None:
            self.config_summary.setHtml(
                "<i>(no config loaded)</i>"
            )
            return
        weights = self._current_weights()
        lines = [
            f"<b>Reaction:</b> {self.cfg.name}"
            + (f" ({self.cfg.pathway})" if self.cfg.pathway else ""),
            f"<b>U_eq:</b> {self.cfg.equilibrium_potential:+.3f} V vs RHE",
        ]
        if self.cfg.operating_conditions:
            cond = ", ".join(f"{k}={v}" for k, v in self.cfg.operating_conditions.items())
            lines.append(f"<b>Operating conditions:</b> {cond}")
        lines.append(
            f"<b>Effective weights (renormalised):</b> "
            f"w_A={weights[0]:.3f}, w_S={weights[1]:.3f}, w_C={weights[2]:.3f}"
        )
        for pname in ("activity", "stability", "cost"):
            pillar = self.cfg.pillars[pname]
            descs = ", ".join(d.name for d in pillar.descriptors)
            guards = ", ".join(g.name for g in pillar.guards) if pillar.guards else "(none)"
            lines.append(
                f"<br><b>{pname.title()} pillar</b> - aggregator: {pillar.aggregator}<br>"
                f"&nbsp;&nbsp;descriptors: {descs}<br>"
                f"&nbsp;&nbsp;guards: {guards}"
            )
        if self.df is not None:
            missing = [c for c in self.cfg.all_required_columns() if c not in self.df.columns]
            if missing:
                lines.append(
                    "<br><b style='color:#C0392B'>Missing columns:</b> "
                    + ", ".join(missing)
                )
            else:
                lines.append("<br><b style='color:#27AE60'>All required columns present ✓</b>")
        self.config_summary.setHtml("<br>".join(lines))

    # ==================================================================
    # Data loading
    # ==================================================================

    def _on_load_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open candidate dataframe",
            "",
            "Tabular (*.csv *.tsv *.xlsx *.xls *.json);;All files (*)",
        )
        if not path:
            return
        suffix = Path(path).suffix.lower()
        if suffix not in _TABLE_READERS:
            QMessageBox.critical(
                self, "Unsupported format",
                f"File type {suffix!r} not supported. "
                f"Use one of: {sorted(_TABLE_READERS)}",
            )
            return
        try:
            df = _TABLE_READERS[suffix](path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Failed to load file", f"{path}\n\n{exc}")
            return
        if not isinstance(df, pd.DataFrame) or df.empty:
            QMessageBox.warning(self, "Empty dataframe", f"{path} produced an empty dataframe.")
            return
        self.df = df
        self.df_path = Path(path)
        self.file_label.setText(self.df_path.name)
        self.file_label.setStyleSheet("color: #2C7A4D; font-weight: bold;")

        preview = (
            f"shape: {df.shape[0]} rows × {df.shape[1]} columns\n"
            f"columns: {', '.join(df.columns.astype(str)[:12])}"
            + (f", … (+{len(df.columns) - 12} more)" if len(df.columns) > 12 else "")
            + "\n\n"
            + df.head(5).to_string(index=False, max_colwidth=18)
        )
        self.data_preview.setPlainText(preview)

        self._refresh_config_summary()
        self.statusBar().showMessage(f"Loaded {self.df_path.name} ({len(df)} rows)", 4000)

    def _on_enrich_data(self) -> None:
        if self.df is None:
            QMessageBox.warning(self, "No dataframe", "Load a candidate dataframe first.")
            return
        # Find the element column (try common names)
        element_col = None
        for col in ("element", "symbol", "Element", "Symbol"):
            if col in self.df.columns:
                element_col = col
                break
        if element_col is None:
            QMessageBox.warning(
                self, "No element column",
                "Could not find an element column (expected 'element' or 'symbol'). "
                "The enrichment needs a column with chemical symbols like 'Pt', 'Ni', 'Fe'.\n\n"
                "Rename your element column to 'element' and reload.",
            )
            return
        try:
            from ascicat.prices import enrich_dataframe
            before = set(self.df.columns)
            self.df = enrich_dataframe(
                self.df,
                element_column=element_col,
                add_price=True,
                add_hhi=True,
                add_us_critical=True,
            )
            added = sorted(set(self.df.columns) - before)
            preview = (
                f"shape: {self.df.shape[0]} rows × {self.df.shape[1]} columns\n"
                f"columns: {', '.join(self.df.columns.astype(str)[:12])}"
                + (f", … (+{len(self.df.columns) - 12} more)"
                   if len(self.df.columns) > 12 else "")
                + "\n\n"
                + self.df.head(5).to_string(index=False, max_colwidth=18)
            )
            self.data_preview.setPlainText(preview)
            self._refresh_config_summary()
            msg = f"Added columns: {', '.join(added)}" if added else "Columns already present"
            self.statusBar().showMessage(f"Enrichment done - {msg}", 5000)
            QMessageBox.information(self, "Enrichment complete", msg)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Enrichment failed", str(exc))

    # ==================================================================
    # Calculation
    # ==================================================================

    def _on_run_calculation(self) -> None:
        if self.df is None:
            QMessageBox.warning(self, "No dataframe", "Load a candidate dataframe first.")
            return
        if self.cfg is None:
            QMessageBox.warning(self, "No reaction", "Pick a reaction or load a custom YAML.")
            return
        missing = [c for c in self.cfg.all_required_columns() if c not in self.df.columns]
        if missing:
            enrichable = {"cost_USD_per_kg", "HHI", "is_us_critical_2025", "is_eu_crm_2023"}
            hint = ""
            if enrichable & set(missing):
                hint = (
                    "\n\nTip: cost / HHI / critical-mineral columns can be added "
                    "automatically - click the 'Enrich' button in Tab 1 (requires "
                    "an 'element' column with chemical symbols)."
                )
            QMessageBox.critical(
                self, "Missing columns",
                "The candidate dataframe is missing required columns:\n  "
                + ", ".join(missing) + hint,
            )
            return

        weights = self._current_weights()
        self.run_button.setEnabled(False)
        self.calc_progress.setValue(0)
        self.calc_status.setText("Starting…")
        self.status_progress.setValue(0)
        self.status_progress.setVisible(True)

        self.calc_worker = CalculationWorker(self.cfg, self.df, weights)
        self.calc_worker.progress.connect(self._on_calc_progress)
        self.calc_worker.finished.connect(self._on_calc_finished)
        self.calc_worker.error.connect(self._on_calc_error)
        self.calc_worker.start()

    def _on_calc_progress(self, pct: int, msg: str) -> None:
        self.calc_progress.setValue(pct)
        self.status_progress.setValue(pct)
        self.calc_status.setText(msg)
        self.statusBar().showMessage(msg)

    def _on_calc_finished(self, ranked: pd.DataFrame) -> None:
        from ascicat import pareto_optimal_mask
        try:
            mask = pareto_optimal_mask(
                ranked[["S_activity", "S_stability", "S_cost"]].to_numpy()
            )
            ranked["pareto_optimal"] = mask
        except Exception:  # noqa: BLE001
            pass
        self.ranked = ranked
        self.calc_status.setText("Complete.")
        self.calc_status.setStyleSheet("color: #2ca02c; font-weight: 600;")
        self.run_button.setEnabled(True)
        self.status_progress.setVisible(False)
        self._refresh_stats()
        self._refresh_results_table()
        self._refresh_plot()
        self.tabs.setCurrentIndex(2)
        self.statusBar().showMessage(
            f"Ranked {len(ranked)} candidates "
            f"({int(ranked['ASCI_score'].notna().sum())} with finite ASCI).",
            6000,
        )

    def _on_calc_error(self, msg: str) -> None:
        self.calc_status.setText("Failed.")
        self.calc_status.setStyleSheet("color: #c44536; font-weight: 600;")
        self.run_button.setEnabled(True)
        self.status_progress.setVisible(False)
        QMessageBox.critical(self, "Calculation error", msg)

    # ==================================================================
    # Results table + stats
    # ==================================================================

    def _refresh_stats(self) -> None:
        if self.ranked is None:
            return
        finite = self.ranked["ASCI_score"].dropna()
        n_total = len(self.ranked)
        n_finite = len(finite)
        if n_finite == 0:
            self.stats_label.setText("(no finite ASCI scores)")
            return
        top_label = self._row_label(self.ranked.iloc[0])
        n_pareto = int(self.ranked["pareto_optimal"].sum()) if "pareto_optimal" in self.ranked.columns else 0
        pareto_str = f" &nbsp;|&nbsp; <b>Pareto-optimal:</b> {n_pareto}" if n_pareto else ""
        html = (
            f"<b>Total candidates:</b> {n_total:,} &nbsp;|&nbsp; "
            f"<b>Ranked (finite ASCI):</b> {n_finite:,}{pareto_str}<br>"
            f"<b>Top hit:</b> {top_label} &nbsp; "
            f"ASCI={finite.max():.4f}<br>"
            f"<b>ASCI mean ± std:</b> {finite.mean():.4f} ± {finite.std():.4f} &nbsp; "
            f"<b>median:</b> {finite.median():.4f} &nbsp; "
            f"<b>min:</b> {finite.min():.4f}"
        )
        self.stats_label.setText(html)

    def _row_label(self, row: pd.Series) -> str:
        # Order matters: prefer human-friendly material identifiers over
        # synthesis-pipeline IDs. ``slab_comp``/``target composition``
        # / ``symbol`` are typical formula columns; ``bulk_id``/``mp_id``
        # are MP entries; ``sample id`` is the OCx25 GDE label.
        for col in (
            "symbol", "name", "formula", "material", "catalyst",
            "target composition", "xrf composition",
            "slab_comp", "composition", "Ametal", "element",
            "bulk_id", "mp_id", "sample id", "id",
        ):
            if col in row.index:
                value = row[col]
                if pd.notna(value):
                    return str(value)
        return f"row{row.name}"

    def _refresh_results_table(self) -> None:
        if self.ranked is None:
            return
        n = min(self.top_spin.value(), len(self.ranked))
        sub = self.ranked.head(n).copy()
        # Pick the columns we want to show: rank, label-like, S_*, ASCI_score,
        # then descriptor columns from the config.
        priority = ["rank"]
        # Pick the most-informative material-identifier column available.
        # First choice: user-friendly formula (symbol / target composition).
        # Fallback: ``slab_comp`` / ``Ametal`` / ``bulk_id`` etc.
        for col in (
            "symbol", "name", "formula", "material", "catalyst",
            "target composition", "xrf composition",
            "slab_comp", "composition", "Ametal", "element",
            "bulk_id", "mp_id", "sample id",
        ):
            if col in sub.columns:
                priority.append(col)
                break
        for col in ("ASCI_score", "S_activity", "S_stability", "S_cost"):
            if col in sub.columns:
                priority.append(col)
        if "pareto_optimal" in sub.columns:
            priority.append("pareto_optimal")
        descriptor_cols: list[str] = []
        if self.cfg is not None:
            for pillar in self.cfg.pillars.values():
                for d in pillar.descriptors:
                    if d.name in sub.columns and d.name not in priority:
                        descriptor_cols.append(d.name)
        cols = priority + descriptor_cols
        # Drop missing, dedup, preserve order
        cols = [c for c in dict.fromkeys(cols) if c in sub.columns]
        view = sub[cols]

        self.results_table.setRowCount(len(view))
        self.results_table.setColumnCount(len(cols))
        self.results_table.setHorizontalHeaderLabels(cols)

        for i, (_, row) in enumerate(view.iterrows()):
            for j, col in enumerate(cols):
                val = row[col]
                if pd.isna(val):
                    text = "-"
                elif isinstance(val, float):
                    text = f"{val:.4f}"
                else:
                    text = str(val)
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.results_table.setItem(i, j, item)
        self.results_table.resizeColumnsToContents()

    # ==================================================================
    # Visualization
    # ==================================================================

    def _refresh_plot(self) -> None:
        """Render the legacy single-canvas plot (used by save/export).

        The visible UI uses :meth:`_refresh_gallery` instead.
        """
        self._render_choice_into_canvas(
            self.plot_combo.currentText(), self.canvas
        )

    def _refresh_gallery(self) -> None:
        """Render every plot type into its panel canvas in the gallery."""
        if self.ranked is None or self.cfg is None:
            self.statusBar().showMessage(
                "Load a dataset and run Calculate before rendering plots.", 5000
            )
            return
        n = len(self.viz_panels)
        self.viz_progress.setVisible(True)
        self.viz_progress.setRange(0, n)
        for i, plot_name in enumerate(self.viz_panels):
            self.statusBar().showMessage(
                f"Rendering panel {i + 1}/{n}: {plot_name}"
            )
            QApplication.processEvents()
            canvas = self.viz_panels[plot_name]["canvas"]
            self._render_choice_into_canvas(plot_name, canvas)
            self.viz_panels[plot_name]["rendered"] = True
            self.viz_progress.setValue(i + 1)
            QApplication.processEvents()
        self.viz_progress.setVisible(False)
        self.statusBar().showMessage(
            f"Rendered {n} visualization panels.", 4000
        )

    def _render_choice_into_canvas(self, choice: str, canvas: MplCanvas) -> None:
        """Render plot ``choice`` into ``canvas`` (replaces self.canvas dispatch)."""
        canvas.fig.clear()

        if self.ranked is None or self.cfg is None:
            ax = canvas.fig.add_subplot(111)
            ax.text(
                0.5, 0.5, "(no results yet)\nClick Calculate first",
                ha="center", va="center", fontsize=11, color="#5B6770",
            )
            ax.set_axis_off()
            canvas.draw()
            return

        # Temporarily redirect self.canvas so all _plot_* helpers
        # (which write into self.canvas.fig) target our requested canvas.
        saved_canvas = self.canvas
        self.canvas = canvas
        try:
            if (choice.startswith("Activity-Stability-Cost score space")
                    or choice.startswith("Panel A")):
                self._plot_panel_a()
            elif (choice.startswith("Sabatier volcano")
                    or choice.startswith("Panel B")):
                self._plot_panel_b()
            elif (choice.startswith("ASCI iso-contours")
                    or choice.startswith("Panel C")):
                self._plot_panel_c()
            elif (choice.startswith("Top-N catalysts")
                    or choice.startswith("Panel D")):
                self._plot_panel_d()
            elif (choice.startswith("Pillar score distributions")
                    or choice == "Score distributions"):
                self._plot_score_distributions()
            elif choice.startswith("Activity-Stability-Cost ternary"):
                self._plot_ternary()
            elif choice == "Trade-off - Activity vs Stability":
                self._plot_tradeoff(
                    "S_activity", "S_stability",
                    "Activity score (S_A)", "Stability score (S_S)",
                    "Activity vs Stability",
                )
            elif choice == "Trade-off - Activity vs Cost":
                self._plot_tradeoff(
                    "S_activity", "S_cost",
                    "Activity score (S_A)", "Cost score (S_C)",
                    "Activity vs Cost",
                )
            elif choice == "Trade-off - Stability vs Cost":
                self._plot_tradeoff(
                    "S_stability", "S_cost",
                    "Stability score (S_S)", "Cost score (S_C)",
                    "Stability vs Cost",
                )
            elif choice == "Cost-vs-activity (log10 $/kg vs activity)":
                self._plot_log_cost_vs_activity()
            elif choice == "HHI vs activity (supply-risk view)":
                self._plot_hhi_vs_activity()
            elif choice == "Ternary diagram (S_A, S_S, S_C)":
                self._plot_ternary()
            elif choice == "Cumulative ASCI distribution":
                self._plot_cumulative_asci()
            elif choice == "Periodic-table heatmap (mean ASCI per element)":
                self._plot_periodic_table()
            elif choice == "Scaling-relation explorer (descriptor X vs Y)":
                self._plot_scaling_relation()
            elif choice == "Pourbaix window (ΔG_pbx vs S_activity)":
                self._plot_pourbaix_window()
            elif choice == "Weight-scenario rank-shift matrix":
                self._plot_weight_scenario_matrix()
            elif choice == "Pareto-optimal front (3D non-dominated)":
                self._plot_pareto_front()
            elif choice == "Correlation heatmap (descriptors / pillars / ASCI)":
                self._plot_correlation_heatmap()
            elif choice == "Per-element headline ASCI":
                self._plot_per_element()
            elif choice == "Sensitivity rank-confidence bands":
                self._plot_sensitivity_bands()
            else:  # pragma: no cover
                ax = self.canvas.fig.add_subplot(111)
                ax.text(0.5, 0.5, f"{choice}\nnot implemented",
                        ha="center", va="center")
                ax.set_axis_off()
        except Exception:  # noqa: BLE001
            self.canvas.fig.clear()
            ax = self.canvas.fig.add_subplot(111)
            ax.text(
                0.5, 0.5,
                "Failed to render plot:\n\n" + traceback.format_exc(limit=2),
                ha="center", va="center", fontsize=8, color="#c44536",
            )
            ax.set_axis_off()
        # Post-render: descriptor-interval crop + Top-N labels + click
        # picker + hover. Only applied to the "live" canvas, not export.
        if canvas is getattr(self, "_active_user_canvas", canvas):
            try:
                self._apply_threshold_crop(canvas)
            except Exception:  # noqa: BLE001
                pass
            try:
                self._draw_top_n_labels(canvas)
            except Exception:  # noqa: BLE001
                pass
            self._attach_click_picker(canvas)
            self._attach_mplcursors(canvas)
        try:
            self.canvas.fig.tight_layout()
        except Exception:  # noqa: BLE001
            pass
        self.canvas.draw()
        # Restore the legacy single-canvas attribute.
        self.canvas = saved_canvas

    def _apply_threshold_crop(self, canvas: MplCanvas) -> None:
        """If the user toggled 'Crop to descriptor interval', set axis
        limits to the active descriptor thresholds rather than the
        full data range.
        """
        if not getattr(self, "crop_to_interval_chk", None):
            return
        if not self.crop_to_interval_chk.isChecked():
            return
        if self.cfg is None:
            return

        # Build a {column_name: (xmin, xmax)} map from the cfg's params.
        windows: dict[str, tuple[float, float]] = {}
        for pillar in self.cfg.pillars.values():
            for d in pillar.descriptors:
                xmin = d.params.get("x_min")
                xmax = d.params.get("x_max")
                xstar = d.params.get("x_star")
                sigma = d.params.get("sigma") or d.params.get("width")
                if xmin is not None and xmax is not None:
                    windows[d.name] = (float(xmin), float(xmax))
                elif xstar is not None and sigma is not None:
                    half = max(3.0 * float(sigma), float(sigma))
                    windows[d.name] = (
                        float(xstar) - half,
                        float(xstar) + half,
                    )

        # Apply to every axes whose x- or y-label matches a descriptor.
        for ax in canvas.fig.axes:
            for axis_attr, set_lim in (
                ("xaxis", ax.set_xlim),
                ("yaxis", ax.set_ylim),
            ):
                label = getattr(ax, axis_attr).get_label_text()
                for col_name, (lo, hi) in windows.items():
                    if col_name in label:
                        set_lim(lo, hi)
                        break

    def _draw_top_n_labels(self, canvas: MplCanvas) -> None:
        """Annotate the top-N catalysts on every 2D scatter plot."""
        n = getattr(self, "label_topn_spin", None)
        n = n.value() if n is not None else 0
        if n <= 0 or self.ranked is None:
            return
        top = self.ranked.nlargest(n, "ASCI_score")
        for ax in canvas.fig.axes:
            # Skip 3D and image-based axes.
            if ax.name == "3d" or ax.images:
                continue
            xlabel = ax.xaxis.get_label_text()
            ylabel = ax.yaxis.get_label_text()
            if not xlabel or not ylabel:
                continue
            # Match label text to a column in `top` (descriptor or pillar).
            x_col = next(
                (c for c in top.columns if c in xlabel and c != ""),
                None,
            )
            y_col = next(
                (c for c in top.columns if c in ylabel and c != ""),
                None,
            )
            if x_col is None or y_col is None:
                continue
            for _, row in top.iterrows():
                xv = row[x_col]
                yv = row[y_col]
                if pd.isna(xv) or pd.isna(yv):
                    continue
                ax.annotate(
                    self._row_label(row),
                    xy=(xv, yv),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=7,
                    color="#2C3338",
                    bbox=dict(
                        boxstyle="round,pad=0.18",
                        facecolor="#ffffff",
                        edgecolor="#BFC4C9",
                        linewidth=0.5,
                        alpha=0.85,
                    ),
                )

    def _attach_click_picker(self, canvas: MplCanvas) -> None:
        """Wire matplotlib pick + hover events on every scatter so the
        'Selected catalyst' inspector updates as the user moves the mouse
        across data points. Click-to-pin works in addition to live hover.
        Works on 2D and 3D scatters identically.
        """
        if self.ranked is None:
            return
        df = self.ranked.reset_index(drop=True)

        # Make scatter collections pickable + visible to hover.
        for ax in canvas.fig.axes:
            for coll in ax.collections:
                coll.set_picker(True)
                try:
                    coll.set_pickradius(8)
                except Exception:  # noqa: BLE001
                    pass

        # Disconnect previous handlers (avoid stacking on every render).
        for attr in ("_pick_cid", "_motion_cid"):
            cid = getattr(self, attr, None)
            if cid is not None:
                try:
                    canvas.mpl_disconnect(cid)
                except Exception:  # noqa: BLE001
                    pass
                setattr(self, attr, None)

        def _on_pick(event) -> None:  # noqa: ANN001
            ind = getattr(event, "ind", None)
            if ind is None or len(ind) == 0:
                return
            idx = int(ind[0])
            if 0 <= idx < len(df):
                self._show_catalyst_details(df.iloc[idx], idx)

        def _on_hover(event) -> None:  # noqa: ANN001
            ax = event.inaxes
            if ax is None or event.xdata is None or event.ydata is None:
                return
            # Find the nearest data-point index across all collections in this axes.
            best_idx = None
            best_dist = float("inf")
            for coll in ax.collections:
                try:
                    offsets = coll.get_offsets()
                except Exception:  # noqa: BLE001
                    continue
                if offsets is None or len(offsets) == 0:
                    continue
                arr = np.asarray(offsets)
                if arr.ndim != 2 or arr.shape[1] < 2:
                    continue
                dx = arr[:, 0] - event.xdata
                dy = arr[:, 1] - event.ydata
                dist = dx * dx + dy * dy
                local = int(np.argmin(dist))
                if dist[local] < best_dist:
                    best_dist = float(dist[local])
                    best_idx = local
            if best_idx is None or best_idx >= len(df):
                return
            self._show_catalyst_details(df.iloc[best_idx], best_idx)

        self._pick_cid = canvas.mpl_connect("pick_event", _on_pick)
        self._motion_cid = canvas.mpl_connect("motion_notify_event", _on_hover)

    def _on_open_interactive_3d(self) -> None:
        """Render the Activity-Stability-Cost score space as a Plotly
        interactive 3D scatter and open it in the user's browser.

        Plotly gives proper mouse-driven rotate / zoom / pan, native
        hover-tooltips with the catalyst's name + ASCI + pillar
        contributions, and box / lasso selection. Skipped with a notice
        if Plotly is not installed.
        """
        if self.ranked is None or self.cfg is None:
            QMessageBox.information(
                self, "Not ready",
                "Run Calculate first; then this opens the interactive 3D view."
            )
            return
        try:
            import plotly.graph_objects as go
        except ImportError:
            QMessageBox.warning(
                self, "Plotly not installed",
                "Install Plotly to use the interactive 3D view:\n\n"
                "    pip install plotly\n\n"
                "Then restart ASCICat. (Already included in "
                "the [notebooks] / [gui] extras.)"
            )
            return

        df = self.ranked.dropna(subset=["ASCI_score"]).reset_index(drop=True)
        if len(df) == 0:
            return
        labels = df.apply(self._row_label, axis=1)

        # Hover text: catalyst, rank, ASCI, all three pillar contributions.
        hover = [
            f"<b>{lab}</b><br>"
            f"rank {int(r['rank']) if pd.notna(r.get('rank')) else '-'}<br>"
            f"ASCI = {r['ASCI_score']:.4f}<br>"
            f"S_A = {r.get('S_activity', float('nan')):.3f}, "
            f"S_S = {r.get('S_stability', float('nan')):.3f}, "
            f"S_C = {r.get('S_cost', float('nan')):.3f}"
            for lab, (_, r) in zip(labels, df.iterrows(), strict=False)
        ]

        n_top = max(1, int(getattr(self, "label_topn_spin", None).value()
                            if hasattr(self, "label_topn_spin") else 5))
        top = df.nlargest(n_top, "ASCI_score")
        top_labels = top.apply(self._row_label, axis=1)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter3d(
                x=df["S_activity"], y=df["S_stability"], z=df["S_cost"],
                mode="markers",
                marker=dict(
                    size=4, color=df["ASCI_score"], colorscale="Viridis",
                    cmin=0.0, cmax=1.0,
                    colorbar=dict(title="ASCI"),
                    line=dict(width=0),
                ),
                text=hover, hoverinfo="text",
                name="all candidates",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=top["S_activity"], y=top["S_stability"], z=top["S_cost"],
                mode="markers+text",
                marker=dict(size=8, color="#c44536", symbol="diamond"),
                text=top_labels, textposition="top center",
                textfont=dict(color="#1a1a1a", size=11),
                hoverinfo="skip",
                name=f"Top-{n_top}",
            )
        )
        fig.update_layout(
            title=(
                f"Activity-Stability-Cost score space - "
                f"{self.cfg.name} ({self.cfg.pathway})"
            ),
            scene=dict(
                xaxis=dict(title="S_activity", range=[0, 1]),
                yaxis=dict(title="S_stability", range=[0, 1]),
                zaxis=dict(title="S_cost", range=[0, 1]),
            ),
            template="simple_white",
            margin=dict(l=0, r=0, t=40, b=0),
        )

        out = Path(__file__).parent / "_interactive_3d.html"
        try:
            fig.write_html(str(out), auto_open=True, include_plotlyjs="cdn")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(
                self, "Could not open browser",
                f"Plotly failed to write or open the HTML view:\n\n{exc}"
            )
            return
        self.statusBar().showMessage(
            f"Interactive 3D opened in browser ({out.name}).", 5000
        )

    def _show_catalyst_details(self, row: pd.Series, idx: int) -> None:
        """Populate the click-info panel with the selected catalyst's
        name, rank, ASCI, pillar scores, and underlying descriptor values.
        """
        if not hasattr(self, "click_info_text"):
            return
        label = self._row_label(row)
        rank = row.get("rank")
        rank_text = f"{int(rank)}" if pd.notna(rank) else "-"
        asci = row.get("ASCI_score")
        sa = row.get("S_activity")
        ss = row.get("S_stability")
        sc = row.get("S_cost")

        lines = [
            f"<b>{label}</b> &nbsp; (rank {rank_text})",
            f"ASCI = {asci:.4f}" if pd.notna(asci) else "ASCI = NaN",
            f"&nbsp;&nbsp;S_activity = {sa:.4f}" if pd.notna(sa) else "",
            f"&nbsp;&nbsp;S_stability = {ss:.4f}" if pd.notna(ss) else "",
            f"&nbsp;&nbsp;S_cost = {sc:.4f}" if pd.notna(sc) else "",
        ]
        # Append the descriptor columns from the active config.
        if self.cfg is not None:
            for pillar_name in ("activity", "stability", "cost"):
                pillar = self.cfg.pillars.get(pillar_name)
                if pillar is None:
                    continue
                for d in pillar.descriptors:
                    if d.name in row.index and pd.notna(row[d.name]):
                        v = row[d.name]
                        try:
                            lines.append(
                                f"&nbsp;&nbsp;{d.name} = {float(v):.4f} {d.units}"
                            )
                        except (TypeError, ValueError):
                            lines.append(f"&nbsp;&nbsp;{d.name} = {v}")
        html = "<br>".join(s for s in lines if s)
        self.click_info_text.setHtml(html)

    def _attach_mplcursors(self, canvas: MplCanvas) -> None:
        """Best-effort hover labels via mplcursors. Silently no-op if
        the dependency is not installed."""
        try:
            import mplcursors
        except ImportError:
            return
        if self.ranked is None:
            return
        try:
            self._mpl_cursor = mplcursors.cursor(
                canvas.fig, hover=mplcursors.HoverMode.Transient
            )
            df = self.ranked.reset_index(drop=True)
            labels = df.apply(self._row_label, axis=1)

            @self._mpl_cursor.connect("add")
            def _on_hover(sel):  # noqa: ANN001
                idx = int(sel.index) if sel.index is not None else -1
                if 0 <= idx < len(labels):
                    asci = df["ASCI_score"].iloc[idx]
                    sel.annotation.set_text(
                        f"{labels.iloc[idx]}\nASCI = {asci:.4f}"
                    )
                    sel.annotation.get_bbox_patch().set(
                        facecolor="#ffffff", edgecolor="#34495E", alpha=0.95
                    )
        except Exception:  # noqa: BLE001
            self._mpl_cursor = None

    # ----- Panels A-D and combined come from ResultsVisualizer ---------

    def _viz(self) -> ResultsVisualizer:
        return ResultsVisualizer(self.ranked, self.cfg)

    def _plot_panel_a(self) -> None:
        viz = self._viz()
        ax = self.canvas.fig.add_subplot(111, projection="3d")
        viz._draw_3d_panel(ax, label="")
        ax.legend(loc="upper left", fontsize=9, framealpha=0.85)

    def _plot_panel_b(self) -> None:
        viz = self._viz()
        ax = self.canvas.fig.add_subplot(111)
        scatter = viz._draw_volcano_panel(ax, label="")
        if scatter is None:
            ax.text(
                0.5, 0.5, "Volcano unavailable\n(activity descriptor missing)",
                ha="center", va="center", transform=ax.transAxes,
            )
        else:
            cbar = self.canvas.fig.colorbar(scatter, ax=ax, pad=0.02)
            cbar.set_label("ASCI score", fontsize=9)
            cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.legend(loc="lower right", fontsize=8, framealpha=0.9)

    def _plot_panel_c(self) -> None:
        viz = self._viz()
        ax = self.canvas.fig.add_subplot(111)
        contour = viz._draw_landscape_panel(ax, label="")
        if contour is None:
            ax.text(
                0.5, 0.5, "ASCI landscape unavailable\n(cost descriptor missing)",
                ha="center", va="center", transform=ax.transAxes,
            )
        else:
            cbar = self.canvas.fig.colorbar(contour, ax=ax, pad=0.02)
            cbar.set_label("ASCI score", fontsize=9)
            cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    def _plot_panel_d(self) -> None:
        viz = self._viz()
        ax = self.canvas.fig.add_subplot(111)
        viz._draw_top_panel(ax, label="")

    def _plot_combined(self) -> None:
        import matplotlib.pyplot as plt

        fig = self._viz().plot_combined()
        if fig is None:
            return
        old_fig = self.canvas.fig
        new_fig = fig
        new_fig.set_canvas(self.canvas)
        new_fig.set_dpi(old_fig.get_dpi())
        w_px, h_px = self.canvas.get_width_height()
        new_fig.set_size_inches(w_px / new_fig.dpi, h_px / new_fig.dpi)
        self.canvas.figure = new_fig
        self.canvas.fig = new_fig
        try:
            plt.close(old_fig)
        except Exception:  # noqa: BLE001
            pass

    # ----- Trade-offs and distributions --------------------------------

    def _plot_score_distributions(self) -> None:
        ax = self.canvas.fig.add_subplot(111)
        for col, color, label in (
            ("S_activity", PILLAR_COLORS["activity"], "Activity (S_A)"),
            ("S_stability", PILLAR_COLORS["stability"], "Stability (S_S)"),
            ("S_cost", PILLAR_COLORS["cost"], "Cost (S_C)"),
            ("ASCI_score", PILLAR_COLORS["highlight"], "ASCI"),
        ):
            if col in self.ranked.columns:
                ax.hist(
                    self.ranked[col].dropna(), bins=25, alpha=0.55,
                    color=color, label=label, edgecolor="black", linewidth=0.4,
                )
        ax.set_xlabel("Score [0, 1]", fontweight="bold")
        ax.set_ylabel("Frequency", fontweight="bold")
        ax.set_title("Score distributions", fontweight="bold")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_xlim(0, 1)

    def _plot_tradeoff(
        self, x_col: str, y_col: str, x_label: str, y_label: str, title: str
    ) -> None:
        ax = self.canvas.fig.add_subplot(111)
        df = self.ranked.dropna(subset=[x_col, y_col, "ASCI_score"])
        if df.empty:
            ax.text(0.5, 0.5, "(no finite values to plot)",
                    ha="center", va="center")
            ax.set_axis_off()
            return
        sc = ax.scatter(
            df[x_col], df[y_col], c=df["ASCI_score"], cmap="plasma",
            s=46, alpha=0.75, edgecolors="black", linewidth=0.3,
            vmin=0, vmax=1,
        )
        top = df.nlargest(min(10, len(df)), "ASCI_score")
        ax.scatter(
            top[x_col], top[y_col], s=140, facecolors="none",
            edgecolors=PILLAR_COLORS["highlight"], linewidth=1.6,
            label="Top 10",
        )
        for _, row in top.head(5).iterrows():
            ax.annotate(
                self._row_label(row), (row[x_col], row[y_col]),
                xytext=(5, 5), textcoords="offset points", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7),
            )
        ax.set_xlabel(x_label, fontweight="bold")
        ax.set_ylabel(y_label, fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
        cb = self.canvas.fig.colorbar(sc, ax=ax, shrink=0.85)
        cb.set_label("ASCI score")

    # ----- Cost-vs-activity (log scale on x) ----------------------------

    def _plot_log_cost_vs_activity(self) -> None:
        ax = self.canvas.fig.add_subplot(111)
        cost_col = self._find_cost_column()
        if cost_col is None:
            ax.text(0.5, 0.5,
                    "no cost column found in dataframe\n"
                    "(looked for: cost_USD_per_kg, Cost, $/kg)",
                    ha="center", va="center", color="#7F8C8D")
            ax.set_axis_off()
            return
        df = self.ranked.dropna(subset=[cost_col, "S_activity", "ASCI_score"])
        if df.empty:
            ax.text(0.5, 0.5, "(no finite cost / activity)",
                    ha="center", va="center")
            ax.set_axis_off()
            return
        x = np.log10(np.clip(df[cost_col].astype(float).values, 1e-6, None))
        sc = ax.scatter(
            x, df["S_activity"], c=df["ASCI_score"], cmap="viridis",
            s=44, alpha=0.8, edgecolors="black", linewidth=0.3,
            vmin=0, vmax=1,
        )
        top = df.nlargest(min(10, len(df)), "ASCI_score")
        ax.scatter(
            np.log10(np.clip(top[cost_col].astype(float).values, 1e-6, None)),
            top["S_activity"],
            s=140, marker="*", facecolors="none",
            edgecolors=PILLAR_COLORS["highlight"], linewidth=1.6,
            label="Top 10",
        )
        for _, row in top.head(5).iterrows():
            ax.annotate(
                self._row_label(row),
                (np.log10(max(row[cost_col], 1e-6)), row["S_activity"]),
                xytext=(5, 5), textcoords="offset points", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7),
            )
        ax.set_xlabel(f"log10 cost ({cost_col})", fontweight="bold")
        ax.set_ylabel("Activity score (S_A)", fontweight="bold")
        ax.set_title("Cost vs activity - the cheap-and-active frontier",
                     fontweight="bold")
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
        cb = self.canvas.fig.colorbar(sc, ax=ax, shrink=0.85)
        cb.set_label("ASCI")

    def _find_cost_column(self) -> str | None:
        for col in ("cost_USD_per_kg", "Cost", "$/kg", "USD_per_kg"):
            if col in self.ranked.columns:
                return col
        return None

    # ----- HHI vs activity ----------------------------------------------

    def _plot_hhi_vs_activity(self) -> None:
        ax = self.canvas.fig.add_subplot(111)
        if "HHI" not in self.ranked.columns:
            ax.text(0.5, 0.5,
                    "no HHI column in dataframe\n"
                    "(use `ascicat enrich-prices` to add it)",
                    ha="center", va="center", color="#7F8C8D")
            ax.set_axis_off()
            return
        df = self.ranked.dropna(subset=["HHI", "S_activity", "ASCI_score"])
        if df.empty:
            ax.text(0.5, 0.5, "(no finite HHI / activity)", ha="center", va="center")
            ax.set_axis_off()
            return
        sc = ax.scatter(
            df["HHI"], df["S_activity"], c=df["ASCI_score"], cmap="viridis",
            s=44, alpha=0.8, edgecolors="black", linewidth=0.3,
            vmin=0, vmax=1,
        )
        # Reference HHI tiers (US DOJ): <1500 unconcentrated, 1500-2500 moderate, >2500 high
        ax.axvline(1500, color="#27AE60", linestyle=":", linewidth=1,
                   label="HHI=1500 (unconcentrated)")
        ax.axvline(2500, color="#E67E22", linestyle=":", linewidth=1,
                   label="HHI=2500 (high concentration)")
        top = df.nlargest(min(10, len(df)), "ASCI_score")
        ax.scatter(top["HHI"], top["S_activity"], s=130, marker="*",
                   facecolors="none", edgecolors=PILLAR_COLORS["highlight"],
                   linewidth=1.6, label="Top 10")
        ax.set_xlabel("Herfindahl-Hirschman supply index (HHI)", fontweight="bold")
        ax.set_ylabel("Activity score (S_A)", fontweight="bold")
        ax.set_title("Activity vs supply concentration", fontweight="bold")
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
        cb = self.canvas.fig.colorbar(sc, ax=ax, shrink=0.85)
        cb.set_label("ASCI")

    # ----- Ternary diagram ----------------------------------------------

    def _plot_ternary(self) -> None:
        """Barycentric ternary plot of (S_A, S_S, S_C). Each candidate is a
        point inside an equilateral triangle whose vertices are the three
        pillars; the closer a point is to a vertex, the more dominant that
        pillar is in its scoring."""
        ax = self.canvas.fig.add_subplot(111)
        df = self.ranked.dropna(subset=["S_activity", "S_stability", "S_cost",
                                        "ASCI_score"])
        if df.empty:
            ax.text(0.5, 0.5, "(no finite pillar scores)",
                    ha="center", va="center")
            ax.set_axis_off()
            return
        # Normalise so a + s + c = 1 row-wise
        triple = df[["S_activity", "S_stability", "S_cost"]].to_numpy(dtype=float)
        sums = triple.sum(axis=1)
        valid = sums > 1e-12
        triple = triple[valid]
        sums = sums[valid]
        df2 = df.iloc[valid]
        triple = triple / sums[:, None]
        # Barycentric → cartesian
        v0 = np.array([0.0, 0.0])
        v1 = np.array([1.0, 0.0])
        v2 = np.array([0.5, np.sqrt(3) / 2])
        xy = (
            triple[:, 0:1] * v0
            + triple[:, 1:2] * v1
            + triple[:, 2:3] * v2
        )
        # Triangle outline
        tri = np.vstack([v0, v1, v2, v0])
        ax.plot(tri[:, 0], tri[:, 1], color="black", linewidth=1.2)
        # Gridlines (every 20 %)
        for f in (0.2, 0.4, 0.6, 0.8):
            for a, b, _c, _d in (
                (v0 + f * (v1 - v0), v0 + f * (v2 - v0), None, None),
                (v1 + f * (v2 - v1), v1 + f * (v0 - v1), None, None),
                (v2 + f * (v0 - v2), v2 + f * (v1 - v2), None, None),
            ):
                ax.plot([a[0], b[0]], [a[1], b[1]],
                        color="#BDC3C7", linewidth=0.5, linestyle=":")
        # Vertex labels
        ax.text(v0[0] - 0.04, v0[1] - 0.05, "S_activity",
                fontsize=11, fontweight="bold", ha="right")
        ax.text(v1[0] + 0.04, v1[1] - 0.05, "S_stability",
                fontsize=11, fontweight="bold", ha="left")
        ax.text(v2[0], v2[1] + 0.04, "S_cost",
                fontsize=11, fontweight="bold", ha="center")
        sc = ax.scatter(
            xy[:, 0], xy[:, 1], c=df2["ASCI_score"], cmap="viridis",
            s=42, alpha=0.85, edgecolors="black", linewidth=0.3,
            vmin=0, vmax=1,
        )
        n_top = min(10, len(df2))
        top_mask = df2["ASCI_score"].rank(ascending=False, method="first") <= n_top
        if top_mask.any():
            ax.scatter(
                xy[top_mask.values, 0], xy[top_mask.values, 1],
                s=120, marker="*",
                facecolors="none",
                edgecolors=PILLAR_COLORS["highlight"],
                linewidths=1.5,
                label=f"Top {n_top}",
                zorder=5,
            )
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title("Ternary diagram: pillar dominance per candidate",
                     fontweight="bold")
        cb = self.canvas.fig.colorbar(sc, ax=ax, shrink=0.7)
        cb.set_label("ASCI")
        if top_mask.any():
            ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # ----- Cumulative ASCI distribution ---------------------------------

    def _plot_cumulative_asci(self) -> None:
        ax = self.canvas.fig.add_subplot(111)
        finite = self.ranked["ASCI_score"].dropna().sort_values(ascending=False)
        if finite.empty:
            ax.text(0.5, 0.5, "(no finite ASCI)", ha="center", va="center")
            ax.set_axis_off()
            return
        rank_frac = np.arange(1, len(finite) + 1) / len(finite)
        ax.plot(rank_frac, finite.values,
                color=PILLAR_COLORS["highlight"], linewidth=2,
                label=f"n={len(finite)}")
        ax.fill_between(rank_frac, finite.values, alpha=0.18,
                        color=PILLAR_COLORS["highlight"])
        # Reference lines
        for q in (0.25, 0.5, 0.75):
            ax.axvline(q, color="#7F8C8D", linestyle=":", linewidth=0.7)
            ax.text(q, 0.02, f"{int(q * 100)}%", color="#7F8C8D",
                    fontsize=8, ha="center")
        ax.set_xlabel("Top fraction of candidates (ranked)", fontweight="bold")
        ax.set_ylabel("ASCI", fontweight="bold")
        ax.set_title("Cumulative ASCI distribution - discrimination of the screen",
                     fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    # ----- Periodic-table heatmap ---------------------------------------

    def _plot_periodic_table(self) -> None:
        ax = self.canvas.fig.add_subplot(111)
        an = ResultsAnalyzer(self.ranked, self.cfg)
        col = an.detect_element_column()
        if col is None:
            ax.text(0.5, 0.5,
                    "no element-grouping column auto-detected",
                    ha="center", va="center", color="#7F8C8D")
            ax.set_axis_off()
            return
        try:
            stats = an.element_statistics(element_column=col)
        except KeyError as exc:
            ax.text(0.5, 0.5, str(exc), ha="center", va="center", color="#C0392B")
            ax.set_axis_off()
            return
        # Map element symbol → mean ASCI
        score_by_symbol: dict[str, float] = {}
        for symbol in stats.index.astype(str):
            score_by_symbol[symbol] = float(stats.loc[symbol, "ASCI_mean"])
        from matplotlib import colormaps  # noqa: PLC0415
        cmap = colormaps["viridis"]

        for symbol, period, group in _PERIODIC_TABLE_LAYOUT:
            x = group
            y = -period  # flip so period 1 is at top
            score = score_by_symbol.get(symbol)
            if score is None:
                facecolor = "#ECEFF1"
                textcolor = "#7F8C8D"
            else:
                facecolor = cmap(np.clip(score, 0, 1))
                textcolor = "white" if score > 0.45 else "black"
            ax.add_patch(
                matplotlib.patches.Rectangle(
                    (x - 0.45, y - 0.45), 0.9, 0.9,
                    facecolor=facecolor, edgecolor="black", linewidth=0.4,
                )
            )
            ax.text(x, y, symbol, ha="center", va="center",
                    fontsize=8, fontweight="bold", color=textcolor)
        ax.set_xlim(0.2, 18.8)
        ax.set_ylim(-9.8, -0.2)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(
            f"Periodic-table heatmap - mean ASCI by '{col}' value",
            fontweight="bold",
        )
        # Build a manual colorbar
        sm = matplotlib.cm.ScalarMappable(
            cmap=cmap, norm=matplotlib.colors.Normalize(vmin=0, vmax=1)
        )
        cb = self.canvas.fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.02)
        cb.set_label("Mean ASCI")

    # ----- Scaling-relation explorer -----------------------------------

    def _plot_scaling_relation(self) -> None:
        """Plot ΔX vs ΔY for the descriptor pair the user picks.

        For now we pick the first two descriptors in the activity pillar by
        default (the most common scaling relation in catalysis literature is
        between activity descriptors, e.g. ΔG_O vs ΔG_OH for OER).
        """
        ax = self.canvas.fig.add_subplot(111)
        descriptors: list[Any] = []
        for pillar in self.cfg.pillars.values():
            for d in pillar.descriptors:
                if d.name in self.ranked.columns:
                    descriptors.append(d)
        if len(descriptors) < 2:
            ax.text(0.5, 0.5,
                    "Need at least two descriptors in the dataframe to plot a "
                    "scaling relation.\nThe current config has only "
                    f"{len(descriptors)} descriptor(s).",
                    ha="center", va="center", color="#7F8C8D")
            ax.set_axis_off()
            return
        d1, d2 = descriptors[0], descriptors[1]
        df = self.ranked.dropna(subset=[d1.name, d2.name, "ASCI_score"])
        sc = ax.scatter(
            df[d1.name], df[d2.name], c=df["ASCI_score"], cmap="viridis",
            s=44, alpha=0.8, edgecolors="black", linewidth=0.3,
            vmin=0, vmax=1,
        )
        # Linear fit (OLS)
        if len(df) >= 3:
            x = df[d1.name].astype(float).to_numpy()
            y = df[d2.name].astype(float).to_numpy()
            slope, intercept = np.polyfit(x, y, 1)
            r2 = 1 - np.sum((y - (slope * x + intercept)) ** 2) / np.sum(
                (y - y.mean()) ** 2
            ) if np.var(y) > 0 else 0
            xx = np.linspace(x.min(), x.max(), 50)
            ax.plot(xx, slope * xx + intercept, "--", color="#C0392B",
                    linewidth=1.4,
                    label=f"BEP-style fit: y = {slope:.2f} x + {intercept:.2f}\nR² = {r2:.3f}")
            ax.legend(loc="best", fontsize=9)
        ax.set_xlabel(f"{d1.name} [{d1.units}]", fontweight="bold")
        ax.set_ylabel(f"{d2.name} [{d2.units}]", fontweight="bold")
        ax.set_title(
            f"Scaling relation: {d1.name} vs {d2.name}",
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3)
        cb = self.canvas.fig.colorbar(sc, ax=ax, shrink=0.85)
        cb.set_label("ASCI")

    # ----- Pourbaix window ---------------------------------------------

    def _plot_pourbaix_window(self) -> None:
        ax = self.canvas.fig.add_subplot(111)
        # Find a Pourbaix descriptor - column starts with "dG_pbx" by convention
        pbx_col: str | None = None
        for c in self.ranked.columns:
            if c.startswith("dG_pbx"):
                pbx_col = c
                break
        if pbx_col is None:
            ax.text(0.5, 0.5,
                    "No bulk-Pourbaix decomposition energy column found.\n"
                    "(Add a 'dG_pbx_at_<U>V_pH<pH>' column from Materials Project.)",
                    ha="center", va="center", color="#7F8C8D")
            ax.set_axis_off()
            return
        df = self.ranked.dropna(subset=[pbx_col, "S_activity", "ASCI_score"])
        if df.empty:
            ax.text(0.5, 0.5, "(no finite Pourbaix / activity values)",
                    ha="center", va="center")
            ax.set_axis_off()
            return
        sc = ax.scatter(
            df[pbx_col], df["S_activity"], c=df["ASCI_score"], cmap="viridis",
            s=44, alpha=0.85, edgecolors="black", linewidth=0.3,
            vmin=0, vmax=1,
        )
        # Stability cutoff at ΔG_pbx = 0 (boundary of operando-stable window)
        ax.axvline(0.0, color="#27AE60", linewidth=1.2, linestyle="--",
                   label="ΔG_pbx = 0 eV/atom (operando-stable boundary)")
        # 0.05 eV soft tolerance (Singh 2017)
        ax.axvline(0.05, color="#E67E22", linewidth=1.0, linestyle=":",
                   label="τ = 0.05 eV/atom (soft tolerance)")
        top = df.nlargest(min(10, len(df)), "ASCI_score")
        ax.scatter(top[pbx_col], top["S_activity"], s=130, marker="*",
                   facecolors="none", edgecolors=PILLAR_COLORS["highlight"],
                   linewidth=1.6, label="Top 10")
        ax.set_xlabel(f"{pbx_col} [eV/atom]", fontweight="bold")
        ax.set_ylabel("Activity score (S_A)", fontweight="bold")
        ax.set_title("Pourbaix window - operando stability vs activity",
                     fontweight="bold")
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
        cb = self.canvas.fig.colorbar(sc, ax=ax, shrink=0.85)
        cb.set_label("ASCI")

    # ----- Weight-scenario rank-shift matrix ----------------------------

    def _plot_weight_scenario_matrix(self) -> None:
        ax = self.canvas.fig.add_subplot(111)
        # Re-run the calculator under each preset scenario and capture rank
        scenarios = list(DEFAULT_WEIGHT_SCENARIOS)
        rank_columns: dict[str, np.ndarray] = {}
        try:
            calc = ASCICalculator(self.cfg)
        except Exception as exc:  # noqa: BLE001
            ax.text(0.5, 0.5, f"calculator failed:\n{exc}", ha="center", va="center")
            ax.set_axis_off()
            return
        for label, weights in scenarios:
            try:
                ranked = calc.rank(
                    self.df, weights=weights, include_descriptor_scores=False
                )
                rank_columns[label] = pd.to_numeric(
                    ranked["rank"], errors="coerce"
                ).to_numpy()
            except Exception:  # noqa: BLE001
                rank_columns[label] = np.full(len(self.df), np.nan)
        # Take the top-15 in the BASELINE (current) weights for plotting
        base_label = scenarios[0][0]
        base_rank = rank_columns[base_label]
        idx = np.argsort(base_rank)[: min(15, len(base_rank))]
        labels = [
            self._row_label(self.df.iloc[int(i)]) for i in idx
        ]
        matrix = np.vstack(
            [rank_columns[label][idx] for label, _ in scenarios]
        )
        im = ax.imshow(matrix.T, cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels([s[0] for s in scenarios], rotation=20, fontsize=9)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        for i in range(matrix.shape[1]):
            for j in range(matrix.shape[0]):
                v = matrix[j, i]
                if np.isfinite(v):
                    ax.text(j, i, f"{int(v)}", ha="center", va="center",
                            fontsize=7, color="white" if v > matrix.size / 4 else "black")
        ax.set_title(
            "Weight-scenario rank shift\n(rank under each preset; lower is better)",
            fontweight="bold",
        )
        ax.set_xlabel("Weight scenario", fontweight="bold")
        ax.set_ylabel("Top-15 candidates (baseline order)", fontweight="bold")
        cb = self.canvas.fig.colorbar(im, ax=ax, shrink=0.8)
        cb.set_label("Rank")

    # ----- Pareto front -------------------------------------------------

    def _plot_pareto_front(self) -> None:
        ax = self.canvas.fig.add_subplot(111, projection="3d")
        an = ResultsAnalyzer(self.ranked, self.cfg)
        finite = self.ranked.dropna(subset=["S_activity", "S_stability", "S_cost"])
        ax.scatter(
            finite["S_activity"], finite["S_stability"], finite["S_cost"],
            c="#BDC3C7", s=18, alpha=0.55, label=f"Dominated ({len(finite) - len(an.pareto_optimal())})",
        )
        pareto = an.pareto_optimal()
        ax.scatter(
            pareto["S_activity"], pareto["S_stability"], pareto["S_cost"],
            c=PILLAR_COLORS["highlight"], s=80, marker="o",
            edgecolors="black", linewidths=0.6, label=f"Non-dominated ({len(pareto)})",
        )
        ax.set_xlabel("S_activity", fontweight="bold")
        ax.set_ylabel("S_stability", fontweight="bold")
        ax.set_zlabel("S_cost", fontweight="bold")
        ax.set_title("Pareto-optimal front (3D non-dominated subset)", fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)
        ax.legend(loc="upper left")

    # ----- Correlation heatmap ------------------------------------------

    def _plot_correlation_heatmap(self) -> None:
        ax = self.canvas.fig.add_subplot(111)
        an = ResultsAnalyzer(self.ranked, self.cfg)
        corr = an.correlation_matrix(method="pearson", include_descriptors=True)
        im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.index)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(corr.index, fontsize=8)
        for i in range(corr.shape[0]):
            for j in range(corr.shape[1]):
                ax.text(
                    j, i, f"{corr.iloc[i, j]:.2f}",
                    ha="center", va="center",
                    color="white" if abs(corr.iloc[i, j]) > 0.5 else "black",
                    fontsize=7,
                )
        ax.set_title("Pearson correlation - descriptors / pillar scores / ASCI",
                     fontweight="bold")
        cb = self.canvas.fig.colorbar(im, ax=ax, shrink=0.8)
        cb.set_label("ρ")

    # ----- Per-element bar chart ---------------------------------------

    def _plot_per_element(self) -> None:
        ax = self.canvas.fig.add_subplot(111)
        an = ResultsAnalyzer(self.ranked, self.cfg)
        col = an.detect_element_column()
        if col is None:
            ax.text(0.5, 0.5,
                    "no element-grouping column auto-detected\n"
                    "(tried: element, Ametal, metal, symbol, catalyst, name)",
                    ha="center", va="center", color="#7F8C8D")
            ax.set_axis_off()
            return
        try:
            stats = an.element_statistics(element_column=col)
        except KeyError as exc:
            ax.text(0.5, 0.5, str(exc), ha="center", va="center", color="#C0392B")
            ax.set_axis_off()
            return
        # Show top 15 by mean ASCI
        top = stats.head(15)
        x = np.arange(len(top))
        width = 0.35
        ax.bar(x - width / 2, top["ASCI_mean"], width=width,
               color=PILLAR_COLORS["highlight"], label="mean ASCI",
               edgecolor="black", linewidth=0.4)
        ax.bar(x + width / 2, top["ASCI_max"], width=width,
               color="#9B59B6", label="max ASCI",
               edgecolor="black", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(top.index.astype(str), rotation=45, ha="right", fontsize=9)
        ax.set_ylabel("ASCI", fontweight="bold")
        ax.set_xlabel(f"Group ({col})", fontweight="bold")
        ax.set_title("Per-element headline ASCI (mean and max)", fontweight="bold")
        ax.legend(loc="upper right")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, axis="y")

    # ----- Sensitivity rank bands ---------------------------------------

    def _plot_sensitivity_bands(self) -> None:
        ax = self.canvas.fig.add_subplot(111)
        if self.sensitivity_df is None:
            ax.text(0.5, 0.5, "No sensitivity bootstrap yet -\n"
                    "run one in tab 5 first.",
                    ha="center", va="center", color="#7F8C8D")
            ax.set_axis_off()
            return
        boot = self.sensitivity_df.copy()
        # Sort by median rank for readability; cap at 25 candidates
        boot = boot.sort_values("rank_median").head(25)
        labels = []
        for idx in boot.index:
            try:
                labels.append(self._row_label(self.ranked.loc[idx]))
            except Exception:  # noqa: BLE001
                labels.append(f"row{idx}")
        y = np.arange(len(boot))
        med = boot["rank_median"].values
        lo = boot["rank_p5"].values
        hi = boot["rank_p95"].values
        ax.errorbar(
            med, y, xerr=[med - lo, hi - med], fmt="o",
            color=PILLAR_COLORS["highlight"],
            ecolor="#7F8C8D", capsize=4, markersize=6,
        )
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Rank (lower is better)", fontweight="bold")
        ax.set_title("Rank percentile bands (5–95 %) under bootstrap",
                     fontweight="bold")
        ax.grid(True, alpha=0.3, axis="x")

    # ==================================================================
    # Sensitivity tab handlers
    # ==================================================================

    def _on_sens_mode_changed(self, index: int) -> None:
        if index == 0:  # weights
            self.sens_sigma_label.setText("Perturbation σ:")
            self.sens_sigma_spin.setValue(0.05)
            self.sens_sigma_spin.setEnabled(True)
        elif index == 2:  # scoring ranges
            self.sens_sigma_label.setText("Range σ (relative):")
            self.sens_sigma_spin.setValue(0.10)
            self.sens_sigma_spin.setEnabled(True)
        else:  # descriptor
            self.sens_sigma_label.setText("Perturbation σ:")
            self.sens_sigma_spin.setEnabled(False)

    @staticmethod
    def _parse_top_k(text: str) -> tuple[int, ...]:
        """Parse the comma-separated top-k field into positive ints.

        Tolerant of stray separators and blanks; non-integer or non-positive
        tokens are dropped rather than raising, so a typo never blocks a run.
        Order is preserved and duplicates removed.
        """
        ks: list[int] = []
        for tok in text.replace(";", ",").split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                k = int(tok)
            except ValueError:
                continue
            if k >= 1:
                ks.append(k)
        return tuple(dict.fromkeys(ks))

    def _on_run_sensitivity(self) -> None:
        if self.df is None or self.cfg is None:
            QMessageBox.warning(
                self, "Not ready",
                "Load a dataframe and pick a reaction first.",
            )
            return
        mode_text = self.sens_mode_combo.currentText()
        if mode_text.startswith("weights"):
            mode = "weights"
        elif mode_text.startswith("scoring"):
            mode = "scoring_range"
        else:
            mode = "descriptor"
        n = self.sens_n_spin.value()
        sigma = self.sens_sigma_spin.value()
        if mode == "descriptor" and not self.cfg.all_uncertainty_columns():
            QMessageBox.information(
                self, "No descriptor uncertainty defined",
                "The descriptor-σ bootstrap needs at least one descriptor with "
                "an 'uncertainty_column' and the matching σ column in your data. "
                "This configuration defines none.\n\n"
                "Use the 'weights' or 'scoring ranges' mode instead, or set "
                "uncertainty_column on a descriptor and add its σ column to the "
                "data, then re-run.",
            )
            return
        seed = self.sens_seed_spin.value()
        top_k = self._parse_top_k(self.sens_topk_edit.text())
        self.sens_progress.setValue(0)
        self.sens_status.setText(f"Bootstrap (mode={mode}, n={n})…")
        self.sens_status.setStyleSheet("color: #34495E;")
        self.sens_worker = SensitivityWorker(
            self.cfg, self.df, mode, n, sigma, seed, top_k=top_k
        )
        self.sens_worker.progress.connect(self._on_sens_progress)
        self.sens_worker.finished.connect(self._on_sens_finished)
        self.sens_worker.error.connect(self._on_sens_error)
        self.sens_worker.start()

    def _on_sens_progress(self, pct: int, msg: str) -> None:
        self.sens_progress.setValue(pct)
        self.sens_status.setText(msg)

    def _on_sens_finished(self, df: pd.DataFrame) -> None:
        # The bootstrap output is row-aligned to the input; prepend a candidate
        # label so the table identifies each material, not just its statistics.
        src = self.df if self.df is not None else self.ranked
        if src is not None and len(src) == len(df):
            label_col = next(
                (c for c in ("name", "formula", "symbol", "AandB",
                             "slab_identifier", "catalyst")
                 if c in src.columns and src[c].notna().any()),
                None,
            )
            if label_col is not None:
                df = df.copy()
                df.insert(0, "candidate", src[label_col].to_numpy())
        self.sensitivity_df = df
        self.sens_status.setText(
            f"✓ Bootstrap complete ({len(df)} candidates, "
            f"{df.shape[1]} columns)"
        )
        self.sens_status.setStyleSheet("color: #2C7A4D; font-weight: 600;")
        # Populate the sensitivity table
        cols = list(df.columns)
        self.sens_table.setRowCount(min(len(df), 50))
        self.sens_table.setColumnCount(len(cols))
        self.sens_table.setHorizontalHeaderLabels(cols)
        # Sort by rank_median if present
        view = df.sort_values("rank_median").head(50) if "rank_median" in df.columns else df.head(50)
        for i, (_, row) in enumerate(view.iterrows()):
            for j, col in enumerate(cols):
                val = row[col]
                if pd.isna(val):
                    text = "-"
                elif isinstance(val, float):
                    text = f"{val:.4f}"
                else:
                    text = str(val)
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.sens_table.setItem(i, j, item)
        self.sens_table.resizeColumnsToContents()

    def _on_sens_error(self, msg: str) -> None:
        self.sens_status.setText("✗ Bootstrap failed.")
        self.sens_status.setStyleSheet("color: #B53C2F; font-weight: 600;")
        QMessageBox.critical(self, "Sensitivity error", msg)

    def _on_export_sensitivity(self) -> None:
        if self.sensitivity_df is None:
            QMessageBox.warning(self, "No bootstrap", "Run a bootstrap first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export sensitivity bootstrap", "sensitivity.csv",
            "CSV files (*.csv);;TSV (*.tsv)",
        )
        if not path:
            return
        if path.endswith(".tsv"):
            self.sensitivity_df.to_csv(path, sep="\t", index=False)
        else:
            self.sensitivity_df.to_csv(path, index=False)
        self.statusBar().showMessage(f"Wrote {path}", 4000)

    # ==================================================================
    # Export
    # ==================================================================

    def _on_export_top_n(self) -> None:
        if self.ranked is None:
            return
        n = self.top_spin.value()
        rxn = self.cfg.name if self.cfg else "ascicat"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export top-N CSV",
            f"{rxn}_top{n}.csv",
            "CSV files (*.csv);;TSV (*.tsv)",
        )
        if not path:
            return
        sub = self.ranked.head(n)
        if path.endswith(".tsv"):
            sub.to_csv(path, sep="\t", index=False)
        else:
            sub.to_csv(path, index=False)
        self.statusBar().showMessage(f"Wrote {path}", 4000)

    def _on_select_batch(self) -> None:
        if self.ranked is None:
            QMessageBox.warning(self, "Not ready", "Run a calculation first.")
            return
        n = self.batch_n_spin.value()
        lam = self.batch_lambda_spin.value()
        try:
            self.batch_df = select_batch(self.ranked, n, diversity_weight=lam)
        except (ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Batch selection failed", str(exc))
            return
        # Pick the first label column that exists *and* is actually populated;
        # some datasets ship an all-empty identifier column (e.g. slab_identifier).
        name_col = next(
            (c for c in ("name", "formula", "symbol", "AandB", "slab_identifier",
                         "catalyst")
             if c in self.batch_df.columns and self.batch_df[c].notna().any()),
            None,
        )
        if name_col is not None:
            listing = ", ".join(str(v) for v in self.batch_df[name_col])
        elif "rank" in self.batch_df.columns:
            listing = ", ".join(f"rank {int(r)}" for r in self.batch_df["rank"])
        else:
            listing = ", ".join(f"#{int(o)}" for o in self.batch_df["batch_order"])
        QMessageBox.information(
            self, "Diverse batch selected",
            f"{len(self.batch_df)} candidate(s) for the next round (λ={lam:g}):\n\n"
            f"{listing}\n\nUse 'Export batch CSV' to save the full table.",
        )

    def _on_export_batch(self) -> None:
        if self.batch_df is None:
            QMessageBox.warning(self, "Nothing to export", "Select a batch first.")
            return
        rxn = self.cfg.name if self.cfg else "ascicat"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export batch CSV",
            f"{rxn}_batch.csv",
            "CSV files (*.csv);;TSV (*.tsv)",
        )
        if not path:
            return
        if path.endswith(".tsv"):
            self.batch_df.to_csv(path, sep="\t", index=False)
        else:
            self.batch_df.to_csv(path, index=False)
        self.statusBar().showMessage(f"Wrote {path}", 4000)

    def _on_export_full_ranking(self) -> None:
        if self.ranked is None:
            return
        rxn = self.cfg.name if self.cfg else "ascicat"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export full ranking",
            f"{rxn}_ranked.csv",
            "CSV files (*.csv);;TSV (*.tsv);;JSON (*.json)",
        )
        if not path:
            return
        if path.endswith(".tsv"):
            self.ranked.to_csv(path, sep="\t", index=False)
        elif path.endswith(".json"):
            self.ranked.to_json(path, orient="records", indent=2)
        else:
            self.ranked.to_csv(path, index=False)
        self.statusBar().showMessage(f"Wrote {path}", 4000)

    def _on_save_plot(self) -> None:
        if self.ranked is None:
            return
        rxn = self.cfg.name if self.cfg else "ascicat"
        plot_id = self.plot_combo.currentText().split(" - ")[0].replace(" ", "_")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save plot",
            f"{rxn}_{plot_id}.png",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;JPEG (*.jpg)",
        )
        if not path:
            return
        try:
            self.canvas.fig.savefig(path, dpi=600, bbox_inches="tight",
                                    facecolor="white")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Save failed", f"{path}\n\n{exc}")
            return

    def _on_save_panel(self, plot_name: str) -> None:
        """Save a single gallery panel to disk."""
        if self.ranked is None:
            self.statusBar().showMessage(
                "Run Calculate before saving panels.", 4000
            )
            return
        if plot_name not in self.viz_panels:
            return
        canvas = self.viz_panels[plot_name]["canvas"]
        rxn = self.cfg.name if self.cfg else "ascicat"
        plot_id = plot_name.split(" - ")[0].replace(" ", "_").replace("/", "_")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save panel",
            f"{rxn}_{plot_id}.png",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg);;JPEG (*.jpg)",
        )
        if not path:
            return
        try:
            canvas.fig.savefig(path, dpi=600, bbox_inches="tight",
                               facecolor="white")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Save failed", f"{path}\n\n{exc}")
            return
        self.statusBar().showMessage(f"Wrote {path}", 4000)
        self.statusBar().showMessage(f"Wrote {path}", 4000)

    def _on_export_all_panels(self) -> None:
        if self.ranked is None or self.cfg is None:
            QMessageBox.warning(self, "No results", "Run a calculation first.")
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Export every panel into…")
        if not out_dir:
            return
        try:
            written = ResultsVisualizer(self.ranked, self.cfg).generate_publication_figures(
                out_dir, dpi=600, formats=("png", "pdf"), combined=True
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export failed", f"{out_dir}\n\n{exc}")
            return
        QMessageBox.information(
            self, "Export complete",
            f"Wrote {len(written)} files into:\n{out_dir}",
        )
        self.statusBar().showMessage(f"Exported {len(written)} files", 4000)

    # ==================================================================
    # Help dialogs
    # ==================================================================

    def _on_about(self) -> None:
        QMessageBox.about(
            self,
            "About ASCICat",
            f"<h3>ASCICat {__version__}</h3>"
            "<p><b>Activity · Stability · Cost integrated catalyst discovery.</b></p>"
            "<p>Electrocatalyst screening with pluggable descriptors, "
            "literature-grounded scoring functions for HER, OER, ORR, CO2RR (4 "
            "pathways) and NRR; bundled USGS / Johnson-Matthey / EU price + "
            "supply + criticality data; weight, descriptor-σ, and scoring-range "
            "uncertainty propagation through ranking.</p>"
            "<p>Author: Nabil Khossossi · MIT licence · "
            "<a href='https://github.com/NabKh/ASCICat'>github.com/NabKh/ASCICat</a></p>",
        )

    def _on_cite(self) -> None:
        bibtex = (
            f"@software{{Khossossi_ASCICat,\n"
            f"  author  = {{Khossossi, Nabil}},\n"
            f"  title   = {{{{ASCICat: Activity-Stability-Cost Integrated Catalyst Discovery}}}},\n"
            f"  year    = {{2026}},\n"
            f"  url     = {{https://github.com/NabKh/ASCICat}},\n"
            f"  version = {{{__version__}}}\n"
            f"}}\n"
        )
        dlg = QDialog(self)
        dlg.setWindowTitle("Citation (BibTeX)")
        dlg.resize(560, 280)
        v = QVBoxLayout(dlg)
        text = QTextEdit()
        text.setPlainText(bibtex)
        text.setFont(QFont(_MONO_FONT))
        v.addWidget(text)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        bb.rejected.connect(dlg.reject)
        bb.accepted.connect(dlg.accept)
        v.addWidget(bb)
        dlg.exec_()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def launch_gui(argv: list[str] | None = None) -> int:
    """Build a QApplication, show the main window, run the Qt event loop.

    Returns the application's exit code; the CLI uses it as its own exit code.
    """
    args = list(sys.argv if argv is None else argv)
    app = QApplication.instance() or QApplication(args)
    app.setApplicationName("ASCICat")
    app.setApplicationVersion(__version__)
    win = ASCICatMainWindow()
    win.show()
    return app.exec_()


def main(argv: list[str] | None = None) -> int:  # pragma: no cover  (interactive)
    return launch_gui(argv)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
