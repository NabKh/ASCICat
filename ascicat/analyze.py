"""Post-ranking analysis utilities for ASCICat.

Given a ranked dataframe (the output of :meth:`ASCICalculator.rank`),
:class:`ResultsAnalyzer` produces the supplementary statistics that
complement the ranking pipeline:

- **Pareto-optimal subset** in pillar-score space (3D non-domination on
  ``(S_activity, S_stability, S_cost)``) - the candidates that are not
  strictly worse than another candidate on every objective.
- **Correlation matrix** between descriptors, pillar scores, and ASCI -
  Pearson by default, optional Spearman for monotone-but-nonlinear
  relations.
- **Per-element statistics** by an auto-detected element column (``element``,
  ``Ametal``, ``symbol``, ``catalyst``); reports group size, mean / median
  / max ASCI per group, and per-pillar group means.
- **Weight-scenario comparison** - re-run the calculator under a list of
  ``(w_A, w_S, w_C)`` weights without touching the dataframe and report
  the top catalyst, mean ASCI, and Spearman rank correlation against the
  baseline ranking. Useful for assessing rank stability.

All outputs are real pandas / numpy structures suitable for ``.to_csv()``,
``.to_latex()``, or direct embedding in a notebook. No string formatting
or display logic lives here - that belongs in the CLI / GUI layers.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from ascicat.calculator import ASCICalculator
from ascicat.spec import ReactionConfig

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Columns we look for, in priority order, when auto-detecting the
#: per-element grouping column. Matches the convention in single-descriptor screening
#: notebooks and the conftest fixture.
_ELEMENT_COLUMN_CANDIDATES = (
    "element",
    "Ametal",
    "metal",
    "symbol",
    "catalyst",
    "name",
)

DEFAULT_WEIGHT_SCENARIOS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("equal", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),
    ("activity_focused", (0.50, 0.30, 0.20)),
    ("stability_focused", (0.30, 0.50, 0.20)),
    ("cost_focused", (0.30, 0.20, 0.50)),
)
"""Standard four-scenario sweep used in the original screening study notebooks. The
labels match the standard CSV column names so readers can compare across
versions."""

_PILLAR_COLUMNS = ("S_activity", "S_stability", "S_cost")


# ---------------------------------------------------------------------------
# Pareto front
# ---------------------------------------------------------------------------


def pareto_optimal_mask(scores: np.ndarray) -> np.ndarray:
    """Return a boolean mask marking Pareto-optimal rows of a 2-D array.

    A row ``a`` is Pareto-dominated when there exists another row ``b``
    such that ``b >= a`` element-wise and ``b > a`` somewhere. The mask
    is ``True`` for non-dominated rows (Pareto-optimal under the
    convention that all objectives are *maximised*).

    Parameters
    ----------
    scores : np.ndarray of shape (n_rows, n_objectives)
        Objectives to maximise. NaN rows are treated as dominated.

    Returns
    -------
    np.ndarray of shape (n_rows,), dtype bool
    """
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"scores must be 2-D, got shape {arr.shape}")
    n = arr.shape[0]
    mask = np.ones(n, dtype=bool)
    nan_rows = np.any(np.isnan(arr), axis=1)
    mask[nan_rows] = False

    # O(n^2) sweep - fine up to ~50k rows; case studies don't go bigger.
    for i in range(n):
        if not mask[i]:
            continue
        a = arr[i]
        # b dominates a iff b >= a everywhere AND b > a somewhere.
        # Vectorised over j != i.
        ge = np.all(arr >= a, axis=1)
        gt = np.any(arr > a, axis=1)
        dominated = ge & gt
        dominated[i] = False
        if dominated.any():
            mask[i] = False
    return mask


# ---------------------------------------------------------------------------
# Pareto-front quality indicators
# ---------------------------------------------------------------------------


def _hv2d(pts: np.ndarray, ref: np.ndarray) -> float:
    """Exact 2-D dominated hypervolume of a maximisation set above ``ref``."""
    # x descending, y ascending: the non-dominated staircase.
    order = np.lexsort((pts[:, 1], -pts[:, 0]))
    hv = 0.0
    prev_y = ref[1]
    for x, y in pts[order]:
        if y <= prev_y:
            continue
        hv += (x - ref[0]) * (y - prev_y)
        prev_y = y
    return float(hv)


def _hv3d(pts: np.ndarray, ref: np.ndarray) -> float:
    """Exact 3-D dominated hypervolume by slicing along the third objective."""
    order = np.argsort(-pts[:, 2])  # z descending
    p = pts[order]
    hv = 0.0
    active: list[list[float]] = []
    n = len(p)
    for i in range(n):
        active.append([p[i, 0], p[i, 1]])
        next_z = p[i + 1, 2] if i + 1 < n else ref[2]
        thickness = p[i, 2] - next_z
        if thickness > 0:
            hv += _hv2d(np.asarray(active), ref[:2]) * thickness
    return float(hv)


def hypervolume(points: np.ndarray, reference: np.ndarray | None = None) -> float:
    """Dominated hypervolume of a maximisation point set.

    The hypervolume indicator (Zitzler & Thiele, *IEEE Trans. Evol. Comput.*
    **3**, 257, 1999) is the size of the objective-space region dominated by the
    set and bounded below by ``reference``. It is the standard single-number
    summary of how well a Pareto front spans the trade-off: larger is better.

    Parameters
    ----------
    points : np.ndarray of shape (n, d)
        Objectives to maximise (e.g. the pillar scores of a Pareto front).
        Rows with NaN are dropped.
    reference : np.ndarray of shape (d,), optional
        Lower-bound (nadir) point. Defaults to the origin, which is the natural
        choice for pillar scores already normalised to [0, 1].

    Returns
    -------
    float
        The dominated hypervolume. Zero if no point strictly dominates the
        reference.

    Raises
    ------
    NotImplementedError
        For more than three objectives (the exact computation here covers the
        one-, two-, and three-pillar cases; higher dimensions need a dedicated
        algorithm rather than a silent approximation).
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2:
        raise ValueError(f"points must be 2-D, got shape {pts.shape}")
    pts = pts[~np.isnan(pts).any(axis=1)]
    if len(pts) == 0:
        return 0.0
    d = pts.shape[1]
    ref = np.zeros(d) if reference is None else np.asarray(reference, dtype=float)
    if ref.shape != (d,):
        raise ValueError(f"reference must have shape ({d},), got {ref.shape}")
    pts = pts[np.all(pts > ref, axis=1)]
    if len(pts) == 0:
        return 0.0
    pts = pts[pareto_optimal_mask(pts)]
    if d == 1:
        return float(pts[:, 0].max() - ref[0])
    if d == 2:
        return _hv2d(pts, ref)
    if d == 3:
        return _hv3d(pts, ref)
    raise NotImplementedError(
        "exact hypervolume is implemented for ≤3 objectives; "
        f"got {d}. Reduce to the pillar scores or supply a subset."
    )


def crowding_distance(points: np.ndarray) -> np.ndarray:
    """NSGA-II crowding distance for a set of points (Deb et al. 2002).

    A per-point density measure on a front: the sum over objectives of the
    normalised gap to a point's two nearest neighbours. Boundary points (the
    extreme on any objective) receive ``inf``. Larger values sit in sparser
    regions - useful for picking a spread-out subset of a Pareto front.

    Parameters
    ----------
    points : np.ndarray of shape (n, d)

    Returns
    -------
    np.ndarray of shape (n,)
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2:
        raise ValueError(f"points must be 2-D, got shape {pts.shape}")
    n, d = pts.shape
    dist = np.zeros(n, dtype=float)
    if n <= 2:
        dist[:] = np.inf
        return dist
    for m in range(d):
        order = np.argsort(pts[:, m])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = pts[order[-1], m] - pts[order[0], m]
        if span == 0:
            continue
        for k in range(1, n - 1):
            dist[order[k]] += (pts[order[k + 1], m] - pts[order[k - 1], m]) / span
    return dist


# ---------------------------------------------------------------------------
# Data-driven (objective) weighting
# ---------------------------------------------------------------------------


def entropy_weights(matrix: np.ndarray, *, normalize: bool = True) -> np.ndarray:
    """Shannon-entropy objective weights for the columns of ``matrix``.

    Each criterion is weighted by the dispersion of its values: a criterion on
    which candidates barely differ carries little information and gets a small
    weight. Columns must be non-negative (pillar scores already are).

    With ``normalize=True`` (default) each column is first min-max scaled to
    [0, 1], so the weights depend on the relative spread of each criterion
    and not on its offset (on raw values, adding a constant to a column
    changes its weight). ``normalize=False`` applies the entropy formula to
    the raw values, as in ASCICat 1.0.

    .. warning::
        These weights reflect *spread in the data*, not scientific importance.
        A criterion can be highly dispersed yet irrelevant, or near-constant yet
        critical. Use objective weights as a cross-check on a deliberate choice,
        never as a substitute for it.

    Returns
    -------
    np.ndarray of shape (n_columns,)
        Weights, non-negative and summing to 1.
    """
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"matrix must be 2-D, got shape {x.shape}")
    x = x[~np.isnan(x).any(axis=1)]
    n = len(x)
    if n < 2:
        raise ValueError("entropy weighting needs at least 2 rows")
    if (x < 0).any():
        raise ValueError("entropy weighting requires non-negative values")
    if normalize:
        lo, hi = x.min(axis=0), x.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        x = np.where(hi > lo, (x - lo) / span, 0.0)
    col_sums = x.sum(axis=0)
    diversity = np.zeros(x.shape[1], dtype=float)
    for j in range(x.shape[1]):
        if col_sums[j] <= 0:
            continue  # constant-zero column carries no information
        p = x[:, j] / col_sums[j]
        with np.errstate(divide="ignore", invalid="ignore"):
            plogp = np.where(p > 0, p * np.log(p), 0.0)
        entropy = -plogp.sum() / np.log(n)
        diversity[j] = 1.0 - entropy
    total = diversity.sum()
    if total <= 0:
        return np.full(x.shape[1], 1.0 / x.shape[1])
    return diversity / total


def critic_weights(matrix: np.ndarray) -> np.ndarray:
    """CRITIC objective weights (Diakoulaki et al. 1995).

    Combines each criterion's contrast (standard deviation after range
    normalisation) with its conflict (its decorrelation from the others), so a
    criterion that both varies and carries information distinct from the rest is
    weighted more.

    .. warning::
        Like :func:`entropy_weights`, this is a data-driven heuristic, not a
        statement of scientific priority. Treat its output as a cross-check.

    Returns
    -------
    np.ndarray of shape (n_columns,)
        Weights, non-negative and summing to 1.
    """
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"matrix must be 2-D, got shape {x.shape}")
    x = x[~np.isnan(x).any(axis=1)]
    if len(x) < 2:
        raise ValueError("CRITIC weighting needs at least 2 rows")
    rng = x.max(axis=0) - x.min(axis=0)
    rng[rng == 0] = 1.0  # constant column: normalised to 0, contributes no std
    norm = (x - x.min(axis=0)) / rng
    sigma = norm.std(axis=0, ddof=0)
    with warnings.catch_warnings():
        # A constant column makes corrcoef divide by zero -> NaN; expected.
        warnings.simplefilter("ignore", category=RuntimeWarning)
        corr = np.corrcoef(norm, rowvar=False)
    corr = np.atleast_2d(corr)
    corr[np.isnan(corr)] = 0.0
    conflict = (1.0 - corr).sum(axis=1)
    info = sigma * conflict
    total = info.sum()
    if total <= 0:
        return np.full(x.shape[1], 1.0 / x.shape[1])
    return info / total


# ---------------------------------------------------------------------------
# ResultsAnalyzer
# ---------------------------------------------------------------------------


class ResultsAnalyzer:
    """Statistics and comparisons over a ranked dataframe.

    Parameters
    ----------
    ranked_df : pandas.DataFrame
        Output of :meth:`ASCICalculator.rank` - must include
        ``ASCI_score``, ``S_activity``, ``S_stability``, ``S_cost``.
    config : ReactionConfig
        The config used to produce ``ranked_df``. Stored for downstream
        labelling and for :meth:`compare_weight_scenarios`, which needs
        a calculator to re-rank under new weights.
    """

    def __init__(
        self, ranked_df: pd.DataFrame, config: ReactionConfig
    ) -> None:
        if not isinstance(ranked_df, pd.DataFrame):
            raise TypeError("ranked_df must be a pandas DataFrame")
        if not isinstance(config, ReactionConfig):
            raise TypeError("config must be a ReactionConfig")
        for col in ("ASCI_score", *_PILLAR_COLUMNS):
            if col not in ranked_df.columns:
                raise KeyError(
                    f"ranked_df is missing required column {col!r}; "
                    "rank() must be called with include_descriptor_scores=True"
                )
        self.df = ranked_df.copy()
        self.config = config

    # ------------------------------------------------------------------
    # Top-N
    # ------------------------------------------------------------------

    def top_n(self, n: int = 10, *, by: str = "ASCI_score") -> pd.DataFrame:
        """Return the top-N rows sorted by ``by`` (descending). NaN rows go
        to the bottom and are excluded if ``n`` exceeds the finite count."""
        if by not in self.df.columns:
            raise KeyError(f"sort column {by!r} not found in dataframe")
        finite = self.df.dropna(subset=[by])
        return finite.nlargest(int(n), columns=by).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Pareto front
    # ------------------------------------------------------------------

    def pareto_optimal(
        self, *, columns: Iterable[str] = _PILLAR_COLUMNS
    ) -> pd.DataFrame:
        """Return the Pareto-optimal subset (non-dominated, all objectives
        maximised) on the requested columns. By default uses the three
        pillar scores."""
        cols = list(columns)
        missing = [c for c in cols if c not in self.df.columns]
        if missing:
            raise KeyError(f"missing column(s) for Pareto front: {missing}")
        scores = self.df[cols].to_numpy(dtype=float)
        mask = pareto_optimal_mask(scores)
        return self.df[mask].reset_index(drop=True)

    def pareto_hypervolume(
        self,
        *,
        columns: Iterable[str] = _PILLAR_COLUMNS,
        reference: np.ndarray | None = None,
    ) -> float:
        """Dominated hypervolume of the Pareto front in pillar-score space.

        A single number measuring how well the front spans the
        activity-stability-cost trade-off; larger is better. Defaults to the
        three pillar scores with the origin as reference (pillar scores are
        already normalised to [0, 1]). See :func:`hypervolume`.
        """
        cols = list(columns)
        missing = [c for c in cols if c not in self.df.columns]
        if missing:
            raise KeyError(f"missing column(s) for hypervolume: {missing}")
        return hypervolume(self.df[cols].to_numpy(dtype=float), reference)

    def data_driven_weights(
        self,
        *,
        method: str = "entropy",
        columns: Iterable[str] = _PILLAR_COLUMNS,
    ) -> tuple[float, float, float]:
        """Suggest pillar weights from the data (entropy or CRITIC).

        A cross-check on a deliberate weight choice, not a replacement for it -
        objective weighting reflects dispersion in the candidate set, not
        scientific importance (see the warnings on :func:`entropy_weights` /
        :func:`critic_weights`). Returns ``(w_A, w_S, w_C)`` summing to 1.
        """
        cols = list(columns)
        missing = [c for c in cols if c not in self.df.columns]
        if missing:
            raise KeyError(f"missing column(s) for weighting: {missing}")
        mat = self.df[cols].to_numpy(dtype=float)
        if method == "entropy":
            w = entropy_weights(mat)
        elif method == "critic":
            w = critic_weights(mat)
        else:
            raise ValueError(
                f"method must be 'entropy' or 'critic', got {method!r}"
            )
        return (float(w[0]), float(w[1]), float(w[2]))

    # ------------------------------------------------------------------
    # Correlations
    # ------------------------------------------------------------------

    def correlation_matrix(
        self,
        *,
        method: str = "pearson",
        include_descriptors: bool = True,
    ) -> pd.DataFrame:
        """Correlation matrix of ASCI score, pillar scores, and (optionally)
        every descriptor / per-descriptor score column.

        Parameters
        ----------
        method : str
            ``'pearson'`` (default) or ``'spearman'``.
        include_descriptors : bool
            If True (default), include raw descriptor values and
            per-descriptor scores (``s_<name>``) in the matrix.

        Returns
        -------
        pandas.DataFrame
            Square correlation matrix.
        """
        if method not in ("pearson", "spearman"):
            raise ValueError(f"method must be 'pearson' or 'spearman', got {method!r}")

        cols: list[str] = ["ASCI_score", *_PILLAR_COLUMNS]
        if include_descriptors:
            for pillar in self.config.pillars.values():
                for d in pillar.descriptors:
                    if d.name in self.df.columns:
                        cols.append(d.name)
                    s_col = f"s_{d.name}"
                    if s_col in self.df.columns:
                        cols.append(s_col)
        cols = list(dict.fromkeys(cols))  # dedup, preserve order
        sub = self.df[cols].apply(pd.to_numeric, errors="coerce")
        return sub.corr(method=method)

    # ------------------------------------------------------------------
    # Per-element statistics
    # ------------------------------------------------------------------

    def detect_element_column(self) -> str | None:
        """Return the name of the element-grouping column, or ``None`` if
        none of the conventional candidates are present."""
        for col in _ELEMENT_COLUMN_CANDIDATES:
            if col in self.df.columns:
                return col
        return None

    def element_statistics(
        self, *, element_column: str | None = None
    ) -> pd.DataFrame:
        """Per-element / per-group statistics.

        Parameters
        ----------
        element_column : str | None
            Name of the column to group by. If ``None`` (default), the
            first hit in ``_ELEMENT_COLUMN_CANDIDATES`` is used.

        Returns
        -------
        pandas.DataFrame
            One row per element with: ``count``, ``ASCI_mean``,
            ``ASCI_median``, ``ASCI_max``, ``ASCI_std``,
            ``S_activity_mean``, ``S_stability_mean``, ``S_cost_mean``.
        """
        col = element_column or self.detect_element_column()
        if col is None:
            raise KeyError(
                "no element-grouping column found; tried "
                f"{_ELEMENT_COLUMN_CANDIDATES}. Pass element_column= explicitly."
            )
        if col not in self.df.columns:
            raise KeyError(f"column {col!r} not in dataframe")

        grouped = self.df.groupby(col, dropna=True)
        out = grouped["ASCI_score"].agg(
            count="size", mean="mean", median="median", max="max", std="std"
        )
        out = out.rename(
            columns={
                "mean": "ASCI_mean",
                "median": "ASCI_median",
                "max": "ASCI_max",
                "std": "ASCI_std",
            }
        )
        for pcol in _PILLAR_COLUMNS:
            if pcol in self.df.columns:
                out[f"{pcol}_mean"] = grouped[pcol].mean()
        out = out.sort_values("ASCI_mean", ascending=False)
        out.index.name = col
        return out

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def filter_above(
        self, threshold: float, *, column: str = "ASCI_score"
    ) -> pd.DataFrame:
        """Rows with ``column >= threshold``. NaN rows are dropped."""
        if column not in self.df.columns:
            raise KeyError(f"{column!r} not in dataframe")
        return self.df[self.df[column].fillna(-np.inf) >= threshold].reset_index(
            drop=True
        )

    # ------------------------------------------------------------------
    # Weight-scenario comparison
    # ------------------------------------------------------------------

    def compare_weight_scenarios(
        self,
        *,
        scenarios: Iterable[tuple[str, tuple[float, float, float]]] | None = None,
        input_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Re-rank under each weight scenario and report top catalyst /
        mean ASCI / Spearman rank correlation against the baseline ranking.

        Parameters
        ----------
        scenarios : iterable of (label, (w_A, w_S, w_C)), optional
            Defaults to :data:`DEFAULT_WEIGHT_SCENARIOS`.
        input_df : pandas.DataFrame, optional
            The original input dataframe (the one that was passed to
            ``rank()``). If ``None``, the analyzer's own ``df`` is used -
            the calculator will simply ignore the extra ``s_*`` / ``S_*``
            columns it carries.

        Returns
        -------
        pandas.DataFrame
            One row per scenario with: ``label``, ``w_A``, ``w_S``,
            ``w_C``, ``top_label``, ``top_ASCI``, ``mean_ASCI``,
            ``spearman_vs_baseline``, ``kendall_vs_baseline``.
        """
        scenarios = tuple(scenarios) if scenarios is not None else DEFAULT_WEIGHT_SCENARIOS
        if not scenarios:
            raise ValueError("scenarios must contain at least one entry")

        calc = ASCICalculator(self.config)
        src = input_df if input_df is not None else self.df

        baseline = self.df["ASCI_score"].to_numpy(dtype=float)
        labels = (
            self.df["name"].astype(str)
            if "name" in self.df.columns
            else pd.Series([f"row{i}" for i in range(len(self.df))])
        )

        records: list[dict[str, object]] = []
        for label, weights in scenarios:
            ranked = calc.rank(src, weights=weights, include_descriptor_scores=False)
            asci = ranked["ASCI_score"].to_numpy(dtype=float)

            finite = np.isfinite(asci)
            if not finite.any():
                top_label = ""
                top_asci = float("nan")
                mean_asci = float("nan")
            else:
                idx = int(np.nanargmax(asci))
                top_label = (
                    str(labels.iloc[idx])
                    if idx < len(labels)
                    else f"row{idx}"
                )
                top_asci = float(asci[idx])
                mean_asci = float(np.nanmean(asci))

            spearman = _spearman(baseline, asci)
            kendall = _kendall(baseline, asci)

            records.append(
                {
                    "label": label,
                    "w_A": float(weights[0]),
                    "w_S": float(weights[1]),
                    "w_C": float(weights[2]),
                    "top_label": top_label,
                    "top_ASCI": top_asci,
                    "mean_ASCI": mean_asci,
                    "spearman_vs_baseline": spearman,
                    "kendall_vs_baseline": kendall,
                }
            )
        return pd.DataFrame.from_records(records)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """Compact JSON-serialisable summary of headline statistics."""
        finite = self.df["ASCI_score"].dropna()
        out: dict = {
            "reaction": self.config.name,
            "pathway": self.config.pathway,
            "n_total": int(len(self.df)),
            "n_finite": int(len(finite)),
            "asci": (
                {
                    "max": float(finite.max()),
                    "mean": float(finite.mean()),
                    "median": float(finite.median()),
                    "min": float(finite.min()),
                    "std": float(finite.std()),
                }
                if len(finite) > 0
                else None
            ),
            "n_pareto_optimal": int(len(self.pareto_optimal()))
            if all(c in self.df.columns for c in _PILLAR_COLUMNS)
            else None,
            "pareto_hypervolume": float(self.pareto_hypervolume())
            if all(c in self.df.columns for c in _PILLAR_COLUMNS)
            else None,
            "weights_used": list(self.config.default_weights),
        }
        # Top-3 catalysts (label + ASCI) if a label column is available.
        for label_col in ("name", "symbol", "element", "catalyst", "formula"):
            if label_col in self.df.columns:
                top3 = self.top_n(3)
                out["top_3"] = [
                    {
                        "label": str(row[label_col]),
                        "ASCI": float(row["ASCI_score"]),
                        "rank": int(row["rank"])
                        if pd.notna(row.get("rank"))
                        else None,
                    }
                    for _, row in top3.iterrows()
                ]
                break
        return out

    def write_summary_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.summary(), indent=2), encoding="utf-8")
        return p


# ---------------------------------------------------------------------------
# Rank-correlation helpers (kept dependency-free apart from numpy/pandas)
# ---------------------------------------------------------------------------


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation - robust to NaN by pairwise deletion.

    We use ``pandas.Series.rank`` so ties are handled with the standard
    average-rank convention, then take Pearson on the ranks. Returns
    ``nan`` if fewer than 2 finite paired observations remain.
    """
    sa = pd.Series(a, dtype=float)
    sb = pd.Series(b, dtype=float)
    mask = sa.notna() & sb.notna()
    if mask.sum() < 2:
        return float("nan")
    ra = sa[mask].rank()
    rb = sb[mask].rank()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(ra.corr(rb))


def _kendall(a: np.ndarray, b: np.ndarray) -> float:
    sa = pd.Series(a, dtype=float)
    sb = pd.Series(b, dtype=float)
    mask = sa.notna() & sb.notna()
    if mask.sum() < 2:
        return float("nan")
    return float(sa[mask].corr(sb[mask], method="kendall"))


__all__ = [
    "DEFAULT_WEIGHT_SCENARIOS",
    "ResultsAnalyzer",
    "pareto_optimal_mask",
]
