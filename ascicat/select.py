"""Batch candidate selection for closed-loop / self-driving-lab workflows.

Ranking a candidate set answers "which is best"; deciding what to *make next*
also requires diversity. The top ``n`` by score are frequently near-duplicates
- small compositional or facet variants of a single motif - so synthesising
all of them wastes the limited cycles of an autonomous laboratory and learns
little. :func:`select_batch` returns a batch that is simultaneously
high-scoring and mutually diverse.

The selection is greedy farthest-point sampling (Gonzalez, *Theor. Comput.
Sci.* **38**, 293 (1985)) blended with the composite score: the first pick is
the top-scoring candidate, and each subsequent pick maximises a convex
combination of (i) its normalised composite score and (ii) its distance to the
already-chosen batch in a feature space (by default the three pillar scores).
The ``diversity_weight`` knob sets that balance, so the behaviour is
transparent and reproducible rather than a black-box acquisition rule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_PILLAR_COLUMNS = ("S_activity", "S_stability", "S_cost")


def select_batch(
    ranked_df: pd.DataFrame,
    n_select: int,
    *,
    score_col: str = "ASCI_score",
    feature_cols: tuple[str, ...] | None = None,
    pool_size: int | None = None,
    diversity_weight: float = 0.5,
    standardize: bool = True,
) -> pd.DataFrame:
    """Pick a high-scoring, diverse batch of candidates for follow-up.

    Parameters
    ----------
    ranked_df : pandas.DataFrame
        Output of :meth:`ASCICalculator.rank` (or any frame carrying
        ``score_col`` and the feature columns).
    n_select : int
        Number of candidates to return (the synthesis batch size). If larger
        than the eligible pool, the whole pool is returned.
    score_col : str, optional
        Column holding the composite score to maximise. Default
        ``'ASCI_score'``.
    feature_cols : tuple of str, optional
        Columns defining the space in which diversity is measured. Defaults to
        the three pillar scores ``('S_activity', 'S_stability', 'S_cost')`` when
        all are present; otherwise this argument is required (diversity needs a
        space to be measured in).
    pool_size : int, optional
        Quality gate: only the top ``pool_size`` candidates by ``score_col`` are
        eligible. Default ``max(5 * n_select, n_select)`` - wide enough to leave
        room for diversity without admitting poor candidates.
    diversity_weight : float, optional
        Balance ``lambda`` in [0, 1] of the greedy objective
        ``(1 - lambda) * score + lambda * distance``. ``0`` reproduces a pure
        top-``n`` by score; ``1`` is pure farthest-point diversity within the
        pool. Default ``0.5``.
    standardize : bool, optional
        Z-score the feature columns over the pool before measuring distance, so
        no single descriptor dominates by virtue of its units. Default ``True``.

    Returns
    -------
    pandas.DataFrame
        The selected rows (original columns and index preserved) in selection
        order, with an added ``batch_order`` column numbering them 1..k.

    Raises
    ------
    ValueError
        If ``n_select < 1``, ``diversity_weight`` is outside [0, 1], the frame
        is empty, ``score_col`` is missing, feature columns cannot be resolved,
        or no candidate has a finite score and feature vector.
    KeyError
        If a named feature column is absent from ``ranked_df``.
    """
    if n_select < 1:
        raise ValueError(f"n_select must be ≥ 1, got {n_select}")
    if not 0.0 <= diversity_weight <= 1.0:
        raise ValueError(
            f"diversity_weight must be in [0, 1], got {diversity_weight}"
        )
    if len(ranked_df) == 0:
        raise ValueError("ranked_df is empty")
    if score_col not in ranked_df.columns:
        raise KeyError(f"score column {score_col!r} missing from dataframe")

    if feature_cols is None:
        if all(c in ranked_df.columns for c in _PILLAR_COLUMNS):
            feature_cols = _PILLAR_COLUMNS
        else:
            raise ValueError(
                "feature_cols not given and pillar score columns "
                f"{_PILLAR_COLUMNS} are not all present; pass feature_cols "
                "explicitly so diversity has a space to be measured in"
            )
    missing = [c for c in feature_cols if c not in ranked_df.columns]
    if missing:
        raise KeyError(f"feature column(s) not in dataframe: {missing}")

    # Eligible = finite score and finite feature vector.
    cols = [score_col, *feature_cols]
    eligible = ranked_df[np.isfinite(ranked_df[cols].to_numpy(dtype=float)).all(axis=1)]
    if len(eligible) == 0:
        raise ValueError("no candidate has a finite score and feature vector")

    if pool_size is None:
        pool_size = max(5 * n_select, n_select)
    pool = eligible.nlargest(min(pool_size, len(eligible)), score_col)

    k = min(n_select, len(pool))
    feats = pool[list(feature_cols)].to_numpy(dtype=float)
    if standardize:
        mu = feats.mean(axis=0)
        sd = feats.std(axis=0)
        sd[sd == 0] = 1.0  # constant column contributes no distance
        feats = (feats - mu) / sd

    scores = pool[score_col].to_numpy(dtype=float)
    span = scores.max() - scores.min()
    score_norm = (scores - scores.min()) / span if span > 0 else np.ones_like(scores)

    # Pairwise distances; pool is small (~5*n_select) so the dense matrix is cheap.
    diff = feats[:, None, :] - feats[None, :, :]
    dist = np.sqrt((diff**2).sum(axis=-1))
    dscale = dist.max()
    if dscale == 0:  # identical feature vectors: fall back to score-only
        dscale = 1.0

    selected: list[int] = [int(np.argmax(score_norm))]
    lam = diversity_weight
    while len(selected) < k:
        min_dist = dist[:, selected].min(axis=1)
        objective = (1.0 - lam) * score_norm + lam * (min_dist / dscale)
        objective[selected] = -np.inf
        selected.append(int(np.argmax(objective)))

    out = pool.iloc[selected].copy()
    out["batch_order"] = range(1, len(selected) + 1)
    return out
