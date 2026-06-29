"""Figure generation for ASCICat.

Given a ranked dataframe (the output of :meth:`ASCICalculator.rank`) and
its :class:`ReactionConfig`, :class:`ResultsVisualizer` produces a
4-panel publication figure plus optional standalone panels:

- **Panel A** - 3D Pareto space, scatter of ``(S_activity, S_stability,
  S_cost)`` coloured by ASCI, top-N highlighted.
- **Panel B** - rank vs primary activity descriptor (volcano-style),
  with the optimum from the descriptor's scoring params overlaid and a
  quadratic trend on the top-quartile candidates.
- **Panel C** - ASCI contour landscape over (primary activity descriptor,
  log10 cost) with the underlying ASCI grid evaluated through the actual
  config rather than interpolated from raw values.
- **Panel D** - top-N component breakdown showing per-pillar scores.

Auto-adaptation
---------------
Nothing here hard-codes a specific descriptor name. The visualizer
inspects ``config`` to find:

* the primary activity descriptor (``config.activity.descriptors[0]``),
  used as the volcano x-axis;
* the volcano optimum (read from the descriptor's ``params`` - first key
  matching ``x_star`` / ``mu`` / ``dG_star`` / ``optimum``);
* the primary cost descriptor (the first descriptor in the cost pillar
  whose ``direction == 'lower_better'`` - typically ``cost_USD_per_kg``).

If a needed descriptor cannot be inferred (e.g. cost pillar uses HHI
only), the panel that needs it is skipped with a note rather
than producing a misleading figure.

Sampling
--------
For datasets with > ``n_samples`` candidates, a *3D-diverse* sample is
drawn (top-N performers + stratified bins across the three pillar score
axes) so the visual is representative rather than dominated by the
dense centre of the distribution. The full set is preserved on
:attr:`ResultsVisualizer.full_df`.

Optional plotly interactive 3D figure is available via
:meth:`ResultsVisualizer.interactive_3d`; it requires the optional
``plotly`` dependency (``pip install ascicat[notebooks]``) and is skipped
if not installed.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ascicat.scoring_registry import ScoringRegistry
from ascicat.spec import DescriptorSpec, PillarSpec, ReactionConfig

# ---------------------------------------------------------------------------
# Style - mutable so users can override before figure generation.
# ---------------------------------------------------------------------------

_RC_PARAMS = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.linewidth": 1.0,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

PILLAR_COLORS = {
    "activity": "#2CA02C",
    "stability": "#1F77B4",
    "cost": "#FF7F0E",
    "highlight": "#D62728",
}

# Descriptor-param keys that, by convention, label the volcano optimum.
_OPTIMUM_PARAM_KEYS = ("x_star", "mu", "dG_star", "optimum", "x0")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _apply_rc_params() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(_RC_PARAMS)


def _primary_activity_descriptor(config: ReactionConfig) -> DescriptorSpec:
    return config.activity.descriptors[0]


def _primary_cost_descriptor(config: ReactionConfig) -> DescriptorSpec | None:
    """First cost-pillar descriptor with ``direction == 'lower_better'``;
    falls back to the first descriptor if no exact match."""
    for d in config.cost.descriptors:
        if d.direction == "lower_better":
            return d
    return config.cost.descriptors[0] if config.cost.descriptors else None


def _volcano_optimum(descriptor: DescriptorSpec) -> float | None:
    """Read the descriptor's volcano optimum from its scoring params, if
    the scoring shape exposes one. Returns ``None`` for shapes that have
    no optimum (e.g. ``lower_better_log``)."""
    if descriptor.direction != "volcano":
        return None
    for key in _OPTIMUM_PARAM_KEYS:
        if key in descriptor.params:
            try:
                return float(descriptor.params[key])
            except (TypeError, ValueError):
                return None
    return None


def _activity_window(descriptor: DescriptorSpec) -> float | None:
    """Read a half-width parameter from the scoring params (``sigma``,
    ``width``, ``half_width``). Used to shade the activity window in
    Panel B. Returns ``None`` if the descriptor's shape has no width."""
    for key in ("sigma", "width", "half_width", "fwhm"):
        if key in descriptor.params:
            try:
                v = float(descriptor.params[key])
                if v > 0:
                    return v
            except (TypeError, ValueError):
                pass
    return None


_PRETTY_DESCRIPTOR_NAMES: dict[str, str] = {
    "DFT_ads_E": r"$\Delta E_{\mathrm{ads}}$",
    "eta_OER": r"$\eta_{\mathrm{OER}}$",
    "eta_ORR": r"$\eta_{\mathrm{ORR}}$",
    "E_PBX": r"$E_{\mathrm{PBX}}$",
    "dG_H": r"$\Delta G_{\mathrm{H}}$",
    "dG_OH": r"$\Delta G_{\mathrm{OH}}$",
    "cost_USD_per_kg": "Cost",
    "surface_energy": "Surface energy",
    "decomp_pH0_V0": r"$\Delta G_{\mathrm{pbx}}$ (0 V)",
    "decomp_pH0_Vneg05": r"$\Delta G_{\mathrm{pbx}}$ (−0.5 V)",
}


def _pretty_axis_label(descriptor: DescriptorSpec) -> str:
    name = _PRETTY_DESCRIPTOR_NAMES.get(descriptor.name, descriptor.name)
    if descriptor.units:
        return f"{name} ({descriptor.units})"
    return name


def _panel_b_title(descriptor: DescriptorSpec, reaction: str) -> str:
    if descriptor.direction == "volcano":
        return f"Activity volcano — {reaction}"
    pretty = _PRETTY_DESCRIPTOR_NAMES.get(descriptor.name, descriptor.name)
    return f"Rank vs. {pretty} — {reaction}"


def _add_direction_annotation(ax, descriptor: DescriptorSpec) -> None:
    if descriptor.direction == "lower_better":
        ax.annotate(
            r"$\leftarrow$ better", xy=(0.02, 0.02),
            xycoords="axes fraction", fontsize=9,
            color=PILLAR_COLORS["activity"], ha="left", va="bottom",
            fontweight="bold",
        )
    elif descriptor.direction == "higher_better":
        ax.annotate(
            r"better $\rightarrow$", xy=(0.98, 0.02),
            xycoords="axes fraction", fontsize=9,
            color=PILLAR_COLORS["activity"], ha="right", va="bottom",
            fontweight="bold",
        )


def _descriptor_display_range(
    descriptor: DescriptorSpec, data: np.ndarray
) -> tuple[float, float] | None:
    """Compute scientifically appropriate axis limits from scoring params.

    - volcano: covers data (2nd–98th percentile) and optimum ± 2σ,
      capped at ± 4σ so outliers don't drown the volcano shape.
    - lower/higher_better with x_min/x_max: use those boundaries + 8% margin.
    - fallback: None (let matplotlib auto-scale).
    """
    params = descriptor.params
    finite = data[np.isfinite(data)]
    if len(finite) == 0:
        return None

    if descriptor.direction == "volcano":
        x_star = None
        for key in _OPTIMUM_PARAM_KEYS:
            if key in params:
                try:
                    x_star = float(params[key])
                except (TypeError, ValueError):
                    pass
                break
        sigma = None
        for key in ("sigma", "width", "half_width"):
            if key in params:
                try:
                    sigma = float(params[key])
                except (TypeError, ValueError):
                    pass
                break
        if x_star is not None and sigma is not None and sigma > 0:
            p_lo, p_hi = np.percentile(finite, [2, 98])
            data_span = p_hi - p_lo
            if data_span > 4 * sigma:
                lo = max(p_lo, x_star - 3 * sigma)
                hi = min(p_hi, x_star + 3 * sigma)
                margin = (hi - lo) * 0.05
                return (lo - margin, hi + margin)
            return None

    elif descriptor.direction in ("lower_better", "higher_better"):
        x_min = params.get("x_min")
        x_max = params.get("x_max")
        if x_min is not None and x_max is not None:
            x_min, x_max = float(x_min), float(x_max)
            margin = (x_max - x_min) * 0.08
            return (x_min - margin, x_max + margin)

    return None


def _draw_volcano_trend(
    ax, df, descriptor: DescriptorSpec, display_range=None,
) -> None:
    """Draw the theoretical scoring function mapped to rank space."""
    try:
        fn = ScoringRegistry.get(descriptor.scoring)
    except KeyError:
        return
    n = len(df)
    xv = df[descriptor.name].to_numpy(dtype=float)
    finite = xv[np.isfinite(xv)]
    if len(finite) == 0:
        return
    tl_lo = display_range[0] if display_range else float(finite.min())
    tl_hi = display_range[1] if display_range else float(finite.max())
    x_line = np.linspace(tl_lo, tl_hi, 300)
    scores = fn(x_line, descriptor.params)
    rank_line = 1 + (n - 1) * (1.0 - scores)
    label = "Sabatier volcano" if descriptor.direction == "volcano" else "Scoring model"
    ax.plot(
        x_line, rank_line, "--",
        color=PILLAR_COLORS["activity"], linewidth=1.5, alpha=0.55,
        label=label,
    )


def _diverse_3d_sample(
    df: pd.DataFrame, n_samples: int, n_top: int, n_bins: int, seed: int
) -> pd.DataFrame:
    """Stratified-3D sampler. Always includes the top ``n_top`` rows by
    ASCI; fills the rest by drawing roughly evenly from a 3D bin grid in
    pillar-score space, then random-fills any shortfall.

    Self-contained here so viz has no internal cross-dependency.
    """
    rng = np.random.default_rng(seed)

    full = df.sort_values("ASCI_score", ascending=False, kind="stable")
    if len(full) <= n_samples:
        return full.reset_index(drop=True)

    head = full.head(n_top)
    rest = full.iloc[n_top:].copy()

    # Build a 3D bin index over (S_activity, S_stability, S_cost).
    cols = ["S_activity", "S_stability", "S_cost"]
    if not all(c in rest.columns for c in cols):
        # Pillar columns absent → fall back to top-N + uniform-random.
        extra = rest.sample(
            n=min(n_samples - n_top, len(rest)), random_state=int(rng.integers(0, 2**31))
        )
        return pd.concat([head, extra], ignore_index=True)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    edges[-1] += 1e-9  # right-inclusive on the last bin

    def _bin(x: pd.Series) -> np.ndarray:
        return np.clip(np.searchsorted(edges, x.to_numpy(), side="right") - 1, 0, n_bins - 1)

    bin_keys = list(zip(_bin(rest[cols[0]]), _bin(rest[cols[1]]), _bin(rest[cols[2]]), strict=False))
    rest = rest.assign(_bin_key=bin_keys)

    n_extra = n_samples - n_top
    per_bin_target = max(1, n_extra // (n_bins**3))
    picked: list[pd.DataFrame] = []
    for _, group in rest.groupby("_bin_key", sort=False):
        k = min(per_bin_target, len(group))
        if k:
            picked.append(group.sample(n=k, random_state=int(rng.integers(0, 2**31))))
    extras = (
        pd.concat(picked, ignore_index=True)
        if picked
        else rest.iloc[:0].drop(columns=["_bin_key"])
    )
    if "_bin_key" in extras.columns:
        extras = extras.drop(columns=["_bin_key"])

    # Top up with a uniform-random fill if bins didn't yield enough.
    if len(extras) < n_extra:
        already = set(extras.index)
        candidates = rest.drop(columns=["_bin_key"]).loc[~rest.index.isin(already)]
        shortfall = n_extra - len(extras)
        if len(candidates) > 0:
            fill = candidates.sample(
                n=min(shortfall, len(candidates)),
                random_state=int(rng.integers(0, 2**31)),
            )
            extras = pd.concat([extras, fill], ignore_index=True)

    out = pd.concat([head, extras.head(n_extra)], ignore_index=True)
    return out


def _generate_unique_labels(df: pd.DataFrame) -> pd.Series:
    """Return a Series of human-readable, unique row labels for plotting.

    Picks the first available column from a curated list that includes
    user-friendly formula columns (``symbol``, ``target composition``,
    ``slab_comp``) as well as sample / MP IDs. Disambiguates duplicates
    by appending ``-i`` for the i-th repetition.
    """
    for col in (
        "symbol", "name", "formula", "material", "catalyst",
        "target composition", "xrf composition",
        "slab_comp", "composition", "Ametal", "element",
        "bulk_id", "mp_id", "sample id",
    ):
        if col in df.columns:
            base = df[col].astype(str).fillna("?").str.strip()
            break
    else:
        base = pd.Series([f"row{i}" for i in range(len(df))], index=df.index)

    seen: dict[str, int] = {}
    out: list[str] = []
    for label in base:
        if label in seen:
            seen[label] += 1
            out.append(f"{label}-{seen[label]}")
        else:
            seen[label] = 0
            out.append(label)
    return pd.Series(out, index=df.index)


# ---------------------------------------------------------------------------
# ResultsVisualizer
# ---------------------------------------------------------------------------


class ResultsVisualizer:
    """Render figures from a ranked ASCICat dataframe.

    Parameters
    ----------
    ranked_df : pandas.DataFrame
        Output of :meth:`ASCICalculator.rank` - must include ``ASCI_score``,
        ``S_activity``, ``S_stability``, ``S_cost`` and the original
        descriptor columns referenced by ``config``.
    config : ReactionConfig
        The config used to produce ``ranked_df``. Used to label axes and
        to recompute the contour grid in Panel C from first principles.
    n_samples : int, optional
        For datasets above ``n_samples``, a 3D-diverse sample is drawn
        for plotting (the full data is preserved on :attr:`full_df`).
        Default 1500.
    n_top : int, optional
        Top-N catalysts to highlight on every panel. Default 10.
    seed : int, optional
        Seed for the diverse-sample RNG. Default 42.

    Notes
    -----
    On a valid ranked dataframe, panels that cannot be drawn (e.g. cost
    pillar without a numeric cost descriptor) are skipped with a logged
    note rather than emitting an empty figure.
    """

    def __init__(
        self,
        ranked_df: pd.DataFrame,
        config: ReactionConfig,
        *,
        n_samples: int = 1500,
        n_top: int = 10,
        seed: int = 42,
    ) -> None:
        if not isinstance(ranked_df, pd.DataFrame):
            raise TypeError("ranked_df must be a pandas DataFrame")
        if not isinstance(config, ReactionConfig):
            raise TypeError("config must be a ReactionConfig")
        for col in ("ASCI_score", "S_activity", "S_stability", "S_cost"):
            if col not in ranked_df.columns:
                raise KeyError(
                    f"ranked_df is missing required column {col!r}; "
                    "did you forget to call ASCICalculator.rank() with "
                    "include_descriptor_scores=True?"
                )

        self.full_df = ranked_df.copy()
        self.config = config
        self.n_top = max(1, int(n_top))
        self.seed = int(seed)

        # Drop NaN ASCI rows before anything else - they cannot be plotted.
        finite = ranked_df.dropna(subset=["ASCI_score"]).copy()
        if len(finite) == 0:
            raise ValueError(
                "no candidate rows have a finite ASCI score; cannot plot"
            )

        # Diverse-3D sampling for big datasets.
        if len(finite) > n_samples:
            self.df = _diverse_3d_sample(
                finite, n_samples=n_samples, n_top=self.n_top, n_bins=5, seed=self.seed
            )
            self.is_sampled = True
        else:
            self.df = finite.sort_values(
                "ASCI_score", ascending=False, kind="stable"
            ).reset_index(drop=True)
            self.is_sampled = False

        self.df["_label"] = _generate_unique_labels(self.df)

        # Cached descriptor lookups
        self._activity_descriptor = _primary_activity_descriptor(config)
        self._cost_descriptor = _primary_cost_descriptor(config)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_publication_figures(
        self,
        output_dir: str | Path,
        *,
        dpi: int = 600,
        formats: Sequence[str] = ("png", "pdf"),
        combined: bool = True,
    ) -> list[Path]:
        """Render every panel and (optionally) a combined figure.

        Returns
        -------
        list[Path]
            Every file written, in the order produced.
        """
        import matplotlib.pyplot as plt

        _apply_rc_params()
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        written: list[Path] = []
        panels = [
            ("panel_a_3d_pareto", self.plot_3d_pareto),
            ("panel_b_volcano", self.plot_volcano),
            ("panel_c_asci_landscape", self.plot_asci_landscape),
            ("panel_d_top_performers", self.plot_top_performers),
        ]
        for stem, fn in panels:
            fig = fn()
            if fig is None:
                continue
            for fmt in formats:
                path = out_dir / f"{stem}.{fmt}"
                fig.savefig(
                    path,
                    dpi=dpi,
                    bbox_inches="tight",
                    facecolor="white",
                    edgecolor="none",
                )
                written.append(path)
            plt.close(fig)

        if combined:
            fig = self.plot_combined()
            for fmt in formats:
                path = out_dir / f"figure_combined.{fmt}"
                fig.savefig(
                    path,
                    dpi=dpi,
                    bbox_inches="tight",
                    facecolor="white",
                    edgecolor="none",
                )
                written.append(path)
            plt.close(fig)

        return written

    # ------------------------------------------------------------------
    # Panel A - 3D Pareto space
    # ------------------------------------------------------------------

    def plot_3d_pareto(self, *, figsize: tuple[float, float] = (5.5, 5.0)):
        import matplotlib.pyplot as plt

        _apply_rc_params()
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")

        scatter = ax.scatter(
            self.df["S_activity"],
            self.df["S_stability"],
            self.df["S_cost"],
            c=self.df["ASCI_score"],
            s=35,
            alpha=0.7,
            cmap="viridis",
            edgecolors="white",
            linewidths=0.2,
            vmin=0.0,
            vmax=1.0,
        )

        top = self.df.head(self.n_top)
        ax.scatter(
            top["S_activity"],
            top["S_stability"],
            top["S_cost"],
            s=110,
            marker="*",
            facecolors="none",
            edgecolors=PILLAR_COLORS["highlight"],
            linewidths=1.5,
            label=f"Top {self.n_top}",
        )

        ax.set_xlabel("Activity score $S_A$", fontweight="bold")
        ax.set_ylabel("Stability score $S_S$", fontweight="bold")
        ax.set_zlabel("Cost score $S_C$", fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)
        ax.view_init(elev=20, azim=30)

        cbar = plt.colorbar(scatter, ax=ax, pad=0.1, aspect=30, shrink=0.7)
        cbar.set_label("ASCI score", fontweight="bold")
        cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.legend(loc="upper left", fontsize=9, framealpha=0.85)

        title = self._reaction_label()
        ax.set_title(f"3D Pareto space - {title}", pad=12)
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # Panel B - rank vs activity descriptor (volcano view)
    # ------------------------------------------------------------------

    def plot_volcano(self, *, figsize: tuple[float, float] = (5.5, 5.0)):
        import matplotlib.pyplot as plt

        _apply_rc_params()
        d = self._activity_descriptor
        if d.name not in self.df.columns:
            return None

        fig, ax = plt.subplots(figsize=figsize)
        df = self.df.copy()
        df["_rank_local"] = np.arange(1, len(df) + 1)

        scatter = ax.scatter(
            df[d.name],
            df["_rank_local"],
            c=df["ASCI_score"],
            s=42,
            alpha=0.8,
            cmap="viridis",
            edgecolors="white",
            linewidths=0.3,
            vmin=0.0,
            vmax=1.0,
        )

        x_opt = _volcano_optimum(d)
        if x_opt is not None:
            ax.axvline(
                x=x_opt,
                color=PILLAR_COLORS["highlight"],
                linestyle="--",
                linewidth=1.5,
                label=f"Optimum: {x_opt:+.2f} {d.units}",
            )

        window = _activity_window(d)
        if x_opt is not None and window is not None:
            ax.axvspan(
                x_opt - window,
                x_opt + window,
                alpha=0.10,
                color=PILLAR_COLORS["activity"],
                zorder=0,
                label=f"Active window ±{window:.2f}",
            )

        _disp = _descriptor_display_range(d, df[d.name].to_numpy(dtype=float))
        _draw_volcano_trend(ax, df, d, display_range=_disp)

        top = df.head(self.n_top)
        ax.scatter(
            top[d.name],
            top["_rank_local"],
            s=120,
            marker="*",
            facecolors="none",
            edgecolors=PILLAR_COLORS["highlight"],
            linewidths=1.5,
            label=f"Top {self.n_top}",
        )

        ax.set_xlabel(_pretty_axis_label(d), fontweight="bold")
        ax.set_ylabel(f"ASCI rank (1–{len(df)})", fontweight="bold")
        ax.set_ylim(1, len(df))
        ax.invert_yaxis()
        xlim = _descriptor_display_range(d, df[d.name].to_numpy(dtype=float))
        if xlim is not None:
            ax.set_xlim(xlim)
        ax.grid(True, linestyle="--", alpha=0.3)
        cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
        cbar.set_label("ASCI score", fontweight="bold")
        cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
        _add_direction_annotation(ax, d)
        if self.is_sampled:
            ax.text(
                0.98,
                0.02,
                f"n={len(df)} sampled (full set: {len(self.full_df):,})",
                transform=ax.transAxes,
                fontsize=8,
                ha="right",
                va="bottom",
                color="gray",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7),
            )
        ax.set_title(
            _panel_b_title(d, self._reaction_label()), pad=10
        )
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # Panel C - ASCI landscape over (activity descriptor, log-cost)
    # ------------------------------------------------------------------

    def plot_asci_landscape(self, *, figsize: tuple[float, float] = (5.5, 5.0)):
        import matplotlib.pyplot as plt

        _apply_rc_params()
        d_act = self._activity_descriptor
        d_cost = self._cost_descriptor

        if d_act.name not in self.df.columns:
            return None
        if d_cost is None or d_cost.name not in self.df.columns:
            # Cannot draw a 2D landscape; degrade to a 1D variant of Panel B.
            return None

        cost_vals = self.df[d_cost.name].to_numpy(dtype=float)
        # Cost axis must be > 0 to take log10. Treat non-positive as missing.
        cost_pos = np.where(cost_vals > 0, cost_vals, np.nan)
        finite_mask = np.isfinite(self.df[d_act.name].to_numpy(dtype=float)) & np.isfinite(
            cost_pos
        )
        if finite_mask.sum() < 5:
            return None

        df = self.df[finite_mask].copy()
        log_cost = np.log10(df[d_cost.name].to_numpy(dtype=float))

        fig, ax = plt.subplots(figsize=figsize)

        # ---------- evaluate ASCI grid through the actual config ----------
        n_grid = 80
        xlim = _descriptor_display_range(d_act, df[d_act.name].to_numpy(dtype=float))
        if xlim is not None:
            x_min, x_max = xlim
        else:
            x_min, x_max = df[d_act.name].min(), df[d_act.name].max()
        x_range = np.linspace(x_min, x_max, n_grid)
        y_range = np.linspace(log_cost.min(), log_cost.max(), n_grid)
        X, Y = np.meshgrid(x_range, y_range)
        Z = self._evaluate_asci_grid(X, Y, d_act, d_cost)

        levels = np.linspace(0.0, 1.0, 21)
        contour = ax.contourf(X, Y, Z, levels=levels, cmap="viridis", alpha=0.75, vmin=0.0, vmax=1.0)
        contour_lines = ax.contour(
            X, Y, Z, levels=[0.3, 0.45, 0.6, 0.75], colors="white", linewidths=0.7, alpha=0.85
        )
        ax.clabel(contour_lines, inline=True, fontsize=8, fmt="%.2f")

        ax.scatter(
            df[d_act.name],
            log_cost,
            c=df["ASCI_score"],
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            s=22,
            alpha=0.65,
            edgecolors="white",
            linewidths=0.3,
            zorder=3,
        )

        top = df.head(self.n_top)
        ax.scatter(
            top[d_act.name],
            np.log10(top[d_cost.name].to_numpy(dtype=float)),
            s=120,
            marker="*",
            facecolors="none",
            edgecolors=PILLAR_COLORS["highlight"],
            linewidths=1.5,
            label=f"Top {self.n_top}",
        )

        x_opt = _volcano_optimum(d_act)
        if x_opt is not None:
            ax.axvline(
                x=x_opt,
                color=PILLAR_COLORS["highlight"],
                linestyle="--",
                linewidth=1.5,
                label=f"Optimum: {x_opt:+.2f} {d_act.units}",
            )

        ax.set_xlabel(_pretty_axis_label(d_act), fontweight="bold")
        ax.set_ylabel(f"$\\log_{{10}}$ {_pretty_axis_label(d_cost)}", fontweight="bold")
        ax.set_xlim(x_min, x_max)
        ax.grid(True, linestyle="--", alpha=0.3)
        _add_direction_annotation(ax, d_act)
        cbar = plt.colorbar(contour, ax=ax, pad=0.02)
        cbar.set_label("ASCI score", fontweight="bold")
        cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
        ax.set_title(
            f"ASCI landscape - {self._reaction_label()}", pad=10
        )
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # Panel D - top performers component breakdown
    # ------------------------------------------------------------------

    def plot_top_performers(
        self, *, figsize: tuple[float, float] = (6.0, 5.0), n: int | None = None
    ):
        import matplotlib.pyplot as plt

        _apply_rc_params()
        n = n or min(self.n_top, 10)
        top = self.df.head(n).copy()
        if len(top) == 0:
            return None

        fig, ax = plt.subplots(figsize=figsize)
        index = np.arange(len(top))
        width = 0.22

        ax.bar(
            index - width,
            top["S_activity"],
            width,
            label="$S_A$ Activity",
            color=PILLAR_COLORS["activity"],
            edgecolor="black",
            linewidth=0.5,
        )
        ax.bar(
            index,
            top["S_stability"],
            width,
            label="$S_S$ Stability",
            color=PILLAR_COLORS["stability"],
            edgecolor="black",
            linewidth=0.5,
        )
        ax.bar(
            index + width,
            top["S_cost"],
            width,
            label="$S_C$ Cost",
            color=PILLAR_COLORS["cost"],
            edgecolor="black",
            linewidth=0.5,
        )
        ax.scatter(
            index,
            top["ASCI_score"],
            marker="_",
            s=140,
            color="black",
            label="ASCI",
            zorder=10,
            linewidth=2.0,
        )

        ax.set_xticks(index)
        ax.set_xticklabels(top["_label"].tolist(), fontsize=9, rotation=45, ha="right")
        ax.set_ylabel("Score", fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.legend(loc="upper right", fontsize=9, framealpha=0.9)

        for i in range(len(top)):
            ax.text(i, 0.03, f"#{i + 1}", ha="center", va="bottom", fontsize=8, color="dimgray")

        ax.set_title(
            f"Top {len(top)} performers - {self._reaction_label()}", pad=10
        )
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # Combined 4-panel figure
    # ------------------------------------------------------------------

    def plot_combined(self, *, figsize: tuple[float, float] = (12.5, 10.5)):
        import matplotlib.pyplot as plt

        _apply_rc_params()
        fig = plt.figure(figsize=figsize)

        # Panel A
        ax_a = fig.add_subplot(2, 2, 1, projection="3d")
        self._draw_3d_panel(ax_a, label="a")

        # Panel B
        ax_b = fig.add_subplot(2, 2, 2)
        if not self._draw_volcano_panel(ax_b, label="b"):
            ax_b.text(0.5, 0.5, "Activity panel unavailable\n(activity descriptor missing)",
                      ha="center", va="center", transform=ax_b.transAxes)

        # Panel C
        ax_c = fig.add_subplot(2, 2, 3)
        if not self._draw_landscape_panel(ax_c, label="c"):
            ax_c.text(0.5, 0.5, "ASCI landscape unavailable\n(cost descriptor not numeric)",
                      ha="center", va="center", transform=ax_c.transAxes)

        # Panel D
        ax_d = fig.add_subplot(2, 2, 4)
        self._draw_top_panel(ax_d, label="d")

        fig.suptitle(
            f"ASCICat - {self._reaction_label()} screening",
            fontsize=14,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout()
        return fig

    # ------------------------------------------------------------------
    # Interactive 3D (plotly, optional)
    # ------------------------------------------------------------------

    def interactive_3d(self, output_path: str | Path) -> Path | None:
        """Write a self-contained interactive 3D HTML file. Returns the
        path written, or ``None`` if plotly is not installed."""
        try:
            import plotly.graph_objects as go
        except ImportError:
            return None

        df = self.df
        top = df.head(self.n_top)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter3d(
                x=df["S_activity"],
                y=df["S_stability"],
                z=df["S_cost"],
                mode="markers",
                marker=dict(
                    size=4,
                    color=df["ASCI_score"],
                    colorscale="Viridis",
                    opacity=0.7,
                    cmin=0.0,
                    cmax=1.0,
                    colorbar=dict(title="ASCI", thickness=15),
                ),
                text=[
                    f"<b>{row['_label']}</b><br>"
                    f"ASCI: {row['ASCI_score']:.3f}<br>"
                    f"S_A: {row['S_activity']:.3f}<br>"
                    f"S_S: {row['S_stability']:.3f}<br>"
                    f"S_C: {row['S_cost']:.3f}"
                    for _, row in df.iterrows()
                ],
                hoverinfo="text",
                name="Candidates",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=top["S_activity"],
                y=top["S_stability"],
                z=top["S_cost"],
                mode="markers+text",
                marker=dict(size=9, color="red", symbol="diamond"),
                text=[f"#{i + 1}" for i in range(len(top))],
                textposition="top center",
                hoverinfo="skip",
                name=f"Top {self.n_top}",
            )
        )
        fig.update_layout(
            title=f"ASCICat - {self._reaction_label()}",
            scene=dict(
                xaxis_title="Activity score",
                yaxis_title="Stability score",
                zaxis_title="Cost score",
                xaxis=dict(range=[0, 1]),
                yaxis=dict(range=[0, 1]),
                zaxis=dict(range=[0, 1]),
            ),
            margin=dict(l=0, r=0, b=0, t=40),
        )
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(path))
        return path

    # ------------------------------------------------------------------
    # Internal drawing helpers (used by combined figure)
    # ------------------------------------------------------------------

    def _draw_3d_panel(self, ax, *, label: str) -> None:
        scatter = ax.scatter(
            self.df["S_activity"],
            self.df["S_stability"],
            self.df["S_cost"],
            c=self.df["ASCI_score"],
            s=35,
            alpha=0.7,
            cmap="viridis",
            edgecolors="white",
            linewidths=0.2,
            vmin=0,
            vmax=1,
        )
        top = self.df.head(self.n_top)
        ax.scatter(
            top["S_activity"],
            top["S_stability"],
            top["S_cost"],
            s=110,
            marker="*",
            facecolors="none",
            edgecolors=PILLAR_COLORS["highlight"],
            linewidths=1.5,
            label=f"Top {self.n_top}",
        )
        ax.set_xlabel("Activity $S_A$", fontweight="bold")
        ax.set_ylabel("Stability $S_S$", fontweight="bold")
        ax.set_zlabel("Cost $S_C$", fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)
        ax.view_init(elev=20, azim=30)
        if label:
            ax.text2D(-0.05, 1.02, label, transform=ax.transAxes, fontsize=12, fontweight="bold")
        cbar = ax.figure.colorbar(scatter, ax=ax, shrink=0.65, pad=0.1, aspect=30)
        cbar.set_label("ASCI score", fontweight="bold", fontsize=9)
        cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])

    def _draw_volcano_panel(self, ax, *, label: str):
        d = self._activity_descriptor
        if d.name not in self.df.columns:
            return None
        df = self.df.copy()
        df["_rank_local"] = np.arange(1, len(df) + 1)
        scatter = ax.scatter(
            df[d.name],
            df["_rank_local"],
            c=df["ASCI_score"],
            s=40,
            alpha=0.8,
            cmap="viridis",
            edgecolors="white",
            linewidths=0.3,
            vmin=0,
            vmax=1,
        )
        x_opt = _volcano_optimum(d)
        if x_opt is not None:
            ax.axvline(
                x=x_opt,
                color=PILLAR_COLORS["highlight"],
                linestyle="--",
                linewidth=1.5,
                label=f"Optimum: {x_opt:+.2f} {d.units}",
            )
        window = _activity_window(d)
        if x_opt is not None and window is not None:
            ax.axvspan(
                x_opt - window,
                x_opt + window,
                alpha=0.10,
                color=PILLAR_COLORS["activity"],
                zorder=0,
                label=f"Active window ±{window:.2f}",
            )
        _disp = _descriptor_display_range(d, df[d.name].to_numpy(dtype=float))
        _draw_volcano_trend(ax, df, d, display_range=_disp)
        top = df.head(self.n_top)
        ax.scatter(
            top[d.name],
            top["_rank_local"],
            s=110,
            marker="*",
            facecolors="none",
            edgecolors=PILLAR_COLORS["highlight"],
            linewidths=1.5,
            label=f"Top {self.n_top}",
        )
        ax.set_xlabel(_pretty_axis_label(d), fontweight="bold")
        ax.set_ylabel(f"ASCI rank (1–{len(df)})", fontweight="bold")
        ax.set_ylim(1, len(df))
        ax.invert_yaxis()
        xlim = _descriptor_display_range(d, df[d.name].to_numpy(dtype=float))
        if xlim is not None:
            ax.set_xlim(xlim)
        ax.grid(True, linestyle="--", alpha=0.3)
        _add_direction_annotation(ax, d)
        if label:
            ax.text(-0.05, 1.02, label, transform=ax.transAxes, fontsize=12, fontweight="bold")
        return scatter

    def _draw_landscape_panel(self, ax, *, label: str):
        d_act = self._activity_descriptor
        d_cost = self._cost_descriptor
        if d_cost is None or d_act.name not in self.df.columns or d_cost.name not in self.df.columns:
            return None
        cost_vals = self.df[d_cost.name].to_numpy(dtype=float)
        cost_pos = np.where(cost_vals > 0, cost_vals, np.nan)
        finite_mask = np.isfinite(self.df[d_act.name].to_numpy(dtype=float)) & np.isfinite(
            cost_pos
        )
        if finite_mask.sum() < 5:
            return None
        df = self.df[finite_mask].copy()
        log_cost = np.log10(df[d_cost.name].to_numpy(dtype=float))

        n_grid = 80
        xlim = _descriptor_display_range(d_act, df[d_act.name].to_numpy(dtype=float))
        if xlim is not None:
            x_min, x_max = xlim
        else:
            x_min, x_max = df[d_act.name].min(), df[d_act.name].max()
        x_range = np.linspace(x_min, x_max, n_grid)
        y_range = np.linspace(log_cost.min(), log_cost.max(), n_grid)
        X, Y = np.meshgrid(x_range, y_range)
        Z = self._evaluate_asci_grid(X, Y, d_act, d_cost)
        levels = np.linspace(0.0, 1.0, 21)
        contour = ax.contourf(X, Y, Z, levels=levels, cmap="viridis", alpha=0.75, vmin=0, vmax=1)
        contour_lines = ax.contour(
            X, Y, Z, levels=[0.3, 0.45, 0.6, 0.75], colors="white", linewidths=0.7, alpha=0.85,
        )
        ax.clabel(contour_lines, inline=True, fontsize=8, fmt="%.2f")
        ax.scatter(
            df[d_act.name], log_cost, c=df["ASCI_score"], cmap="viridis",
            vmin=0, vmax=1, s=18, alpha=0.65, edgecolors="white",
            linewidths=0.2, zorder=3,
        )
        top = df.head(self.n_top)
        ax.scatter(
            top[d_act.name],
            np.log10(top[d_cost.name].to_numpy(dtype=float)),
            s=110,
            marker="*",
            facecolors="none",
            edgecolors=PILLAR_COLORS["highlight"],
            linewidths=1.5,
            label=f"Top {self.n_top}",
        )
        x_opt = _volcano_optimum(d_act)
        if x_opt is not None:
            ax.axvline(
                x=x_opt,
                color=PILLAR_COLORS["highlight"],
                linestyle="--",
                linewidth=1.5,
                label=f"Optimum: {x_opt:+.2f} {d_act.units}",
            )
        ax.set_xlabel(_pretty_axis_label(d_act), fontweight="bold")
        ax.set_ylabel(f"$\\log_{{10}}$ {_pretty_axis_label(d_cost)}", fontweight="bold")
        ax.set_xlim(x_min, x_max)
        ax.grid(True, linestyle="--", alpha=0.3)
        _add_direction_annotation(ax, d_act)
        if label:
            ax.text(-0.05, 1.02, label, transform=ax.transAxes, fontsize=12, fontweight="bold")
        return contour

    def _draw_top_panel(self, ax, *, label: str) -> None:
        n = min(8, self.n_top, len(self.df))
        top = self.df.head(n).copy()
        index = np.arange(n)
        w = 0.22
        ax.bar(
            index - w,
            top["S_activity"],
            w,
            label="$S_A$",
            color=PILLAR_COLORS["activity"],
            edgecolor="black",
            linewidth=0.3,
        )
        ax.bar(
            index,
            top["S_stability"],
            w,
            label="$S_S$",
            color=PILLAR_COLORS["stability"],
            edgecolor="black",
            linewidth=0.3,
        )
        ax.bar(
            index + w,
            top["S_cost"],
            w,
            label="$S_C$",
            color=PILLAR_COLORS["cost"],
            edgecolor="black",
            linewidth=0.3,
        )
        ax.scatter(index, top["ASCI_score"], marker="_", s=80, color="black", linewidth=1.5, zorder=10)
        ax.set_xticks(index)
        ax.set_xticklabels(top["_label"].tolist(), fontsize=8, rotation=45, ha="right")
        ax.set_ylabel("Score", fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        if label:
            ax.text(-0.05, 1.02, label, transform=ax.transAxes, fontsize=12, fontweight="bold")

    # ------------------------------------------------------------------
    # ASCI evaluation on a grid (Panel C)
    # ------------------------------------------------------------------

    def _evaluate_asci_grid(
        self,
        X: np.ndarray,
        Y_log_cost: np.ndarray,
        d_act: DescriptorSpec,
        d_cost: DescriptorSpec,
    ) -> np.ndarray:
        """Compute ASCI on a grid of (activity descriptor, log10 cost).

        Uses the *actual* configured scoring functions and weights:

        * activity descriptor → its real scorer at the grid x-values
        * cost descriptor → its real scorer evaluated at ``10**Y`` (we
          inverted log10 to get back to the descriptor's natural units)
        * stability is held at the median observed S_S (there is no third
          grid axis); this is an approximation taken from the observed data.
        * the configured top-level pillar weights are then applied.

        Multi-descriptor pillars use the pillar's first descriptor in this
        view; the panel caption documents this. The result renders the
        optimization landscape under the constraint of a 2D plot.
        """
        cfg = self.config
        s_act = self._scorer_eval(d_act, X)
        s_cost = self._scorer_eval(d_cost, np.power(10.0, Y_log_cost))
        # Multi-descriptor activity pillar: combine with the configured
        # aggregator using equal contribution from the unmapped descriptors
        # held at their median observed score (taken from the observed data).
        s_act_full = self._fold_pillar_score(
            cfg.activity, primary_score=s_act, primary_descriptor=d_act
        )
        s_cost_full = self._fold_pillar_score(
            cfg.cost, primary_score=s_cost, primary_descriptor=d_cost
        )

        # Stability: held at the observed 90th-percentile value so the
        # landscape represents what promising (stable) candidates see in
        # (activity, cost) space — avoids all-purple when stability is bimodal.
        s_stab = float(np.nanpercentile(
            self.df["S_stability"].to_numpy(dtype=float), 90
        ))
        s_stab_full = np.full_like(s_act_full, s_stab)

        w_a, w_s, w_c = cfg.default_weights
        Z = w_a * s_act_full + w_s * s_stab_full + w_c * s_cost_full
        return np.clip(Z, 0.0, 1.0)

    @staticmethod
    def _scorer_eval(descriptor: DescriptorSpec, x: np.ndarray) -> np.ndarray:
        scorer = ScoringRegistry.get(descriptor.scoring)
        # ScoringRegistry expects a 1-D numpy array; flatten + restore shape.
        flat = np.asarray(x, dtype=float).ravel()
        scored = scorer(flat, descriptor.params)
        return np.asarray(scored, dtype=float).reshape(np.shape(x))

    def _fold_pillar_score(
        self,
        pillar: PillarSpec,
        *,
        primary_score: np.ndarray,
        primary_descriptor: DescriptorSpec,
    ) -> np.ndarray:
        """Compute a faithful pillar score on the grid.

        For single-descriptor pillars this is just the primary descriptor's
        scorer. For multi-descriptor pillars we substitute the *grid* score
        for the primary descriptor and the *median observed* score for the
        other descriptors, then apply the pillar's real aggregator and
        weights. The substituted values come from the observed data.
        """
        from ascicat.aggregator import PillarAggregator

        n_desc = len(pillar.descriptors)
        if n_desc == 1:
            base = primary_score
        else:
            stack: list[np.ndarray] = []
            shape = np.shape(primary_score)
            for d in pillar.descriptors:
                if d.name == primary_descriptor.name:
                    stack.append(primary_score)
                else:
                    obs = self.df.get(f"s_{d.name}")
                    median = (
                        float(np.nanmedian(obs.to_numpy(dtype=float)))
                        if obs is not None
                        else 0.5
                    )
                    stack.append(np.full(shape, median))
            stacked = np.stack([s.reshape(-1) for s in stack], axis=1)
            agg = PillarAggregator.get(pillar.aggregator)
            weights = np.asarray(pillar.aggregator_weights, dtype=float)
            base = agg(stacked, weights).reshape(shape)

        # Apply guards (held at observed median per guard).
        for g in pillar.guards:
            obs = self.df.get(f"g_{g.name}")
            if obs is not None:
                base = base * float(np.nanmedian(obs.to_numpy(dtype=float)))

        return np.clip(base, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def _reaction_label(self) -> str:
        return self.config.name


# ---------------------------------------------------------------------------
# Convenience top-level functions
# ---------------------------------------------------------------------------


def render_panel_set(
    ranked_df: pd.DataFrame,
    config: ReactionConfig,
    output_dir: str | Path,
    *,
    dpi: int = 600,
    formats: Iterable[str] = ("png", "pdf"),
    n_samples: int = 1500,
    n_top: int = 10,
    seed: int = 42,
) -> list[Path]:
    """Build a :class:`ResultsVisualizer` and write every panel.

    Returns the list of files written.
    """
    viz = ResultsVisualizer(ranked_df, config, n_samples=n_samples, n_top=n_top, seed=seed)
    return viz.generate_publication_figures(
        output_dir, dpi=dpi, formats=tuple(formats)
    )


__all__ = [
    "PILLAR_COLORS",
    "ResultsVisualizer",
    "render_panel_set",
]
