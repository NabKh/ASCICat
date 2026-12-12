"""SensitivityAnalyzer - bootstrap rankings under weight, descriptor, or scoring-range uncertainty.

Three complementary perturbations of the ASCI ranking pipeline:

1. **Weight bootstrap** - perturbs the three pillar weights ``(w_A, w_S, w_C)``
   by absolute Gaussian noise, then clips to non-negative and renormalises
   (Σw=1). This is a clip-and-renormalise scheme, not a Euclidean projection
   onto the simplex and not a Dirichlet draw: renormalisation removes the
   common-mode part of the noise, so the realised standard deviation of each
   weight is about σ·sqrt(2/3) for three equal weights, and a weight of zero
   acquires a small positive mean.
   Reveals how sensitive a catalyst's rank is to the (largely subjective)
   choice of pillar weights. This generalises the original single-descriptor
   sensitivity tools.

2. **Descriptor-uncertainty bootstrap** - perturbs each descriptor column
   by noise drawn from its own σ column (for example an ML-prediction σ or
   a DFT error estimate). Descriptors scored on a log scale (prices, rates,
   currents) are strictly positive and are perturbed log-normally with mean
   x and standard deviation σ; all others are perturbed by Gaussian noise.
   Guard descriptors are never perturbed. Reveals how sensitive a
   catalyst's rank is to the data uncertainty.

3. **Scoring-range bootstrap** - perturbs the range parameters (``x_min``,
   ``x_max``) of scoring functions by a mean-one log-normal multiplier
   (parameters equal to zero cannot be scaled and are left unchanged, with a
   warning). Reveals how
   sensitive a catalyst's rank is to the (often arbitrary) choice of
   normalisation boundaries.

For each catalyst the result is summarised as a rank distribution:
median, 5th and 95th percentiles, mean, standard deviation, and the fraction
of draws in which its score was undefined (``frac_nan``). Within each draw,
ranks are ordinal: exact ties are broken uniformly at random, and candidates
with an undefined score are placed after all scored candidates. The selection
probability ``prob_top{k}`` counts only draws in which the candidate had a
defined score and an ordinal rank of at most k, so over all candidates it
sums to at most k. These are Monte Carlo propagation bands under the stated
perturbation model, not resampling confidence intervals. A catalyst
that is robustly top-tier across the bootstrap (median rank low,
narrow [p5, p95] band) is a strong candidate for follow-up study.

Reproducibility
---------------
All sampling uses :class:`numpy.random.Generator` from ``default_rng``.
Pass ``seed`` to make a run bit-for-bit reproducible. Without a seed,
each call uses fresh entropy.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from ascicat.calculator import ASCICalculator


class SensitivityAnalyzer:
    """Bootstrap-based sensitivity / uncertainty propagation.

    Parameters
    ----------
    calculator : ASCICalculator
        The calculator (which carries the ``ReactionConfig``).
    df : pandas.DataFrame
        The candidate dataframe. Must satisfy
        ``calculator.config.all_required_columns``.
    """

    def __init__(self, calculator: ASCICalculator, df: pd.DataFrame) -> None:
        if not isinstance(calculator, ASCICalculator):
            raise TypeError("calculator must be an ASCICalculator")
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")
        # Validate required columns up-front (the calculator itself would,
        # but for sensitivity we want to fail fast).
        required = set(calculator.config.all_required_columns())
        missing = required - set(df.columns)
        if missing:
            raise KeyError(
                f"sensitivity input dataframe is missing required column(s): "
                f"{sorted(missing)}"
            )
        self._calculator = calculator
        self._df = df.copy()  # defensive copy

    # ------------------------------------------------------------------
    # Weight bootstrap
    # ------------------------------------------------------------------

    def weight_bootstrap(
        self,
        n_samples: int = 1000,
        *,
        sigma: float = 0.05,
        seed: int | None = None,
        top_k: tuple[int, ...] = (),
    ) -> pd.DataFrame:
        """Bootstrap rank distributions under perturbations of pillar weights.

        For each of ``n_samples`` iterations, a perturbation
        :math:`\\delta_i \\sim \\mathcal{N}(0, \\sigma)` is added to each
        pillar weight, then the result is clipped to ≥ 0 and renormalised
        so :math:`\\sum_i w_i = 1`. The calculator is rerun and the rank
        of every catalyst recorded.

        Parameters
        ----------
        n_samples : int, optional
            Number of bootstrap iterations. Default 1000. ≥ 200 is
            recommended for stable percentiles.
        sigma : float, optional
            Standard deviation of the absolute Gaussian perturbation added
            to each weight before clipping and renormalisation (default
            0.05, about 15 % of an equal weight of 1/3). The realised
            spread of each weight is smaller (about 0.041 for three equal
            weights at σ = 0.05) because renormalisation removes the
            common-mode part of the noise.
        seed : int | None, optional
            Seed for reproducibility.
        top_k : tuple of int, optional
            Rank thresholds for selection probabilities. For each ``k`` the
            output gains a ``prob_top{k}`` column holding the fraction of
            bootstrap samples in which the catalyst ranked within the best k.
            Empty by default (no such columns added).

        Returns
        -------
        pandas.DataFrame
            Same row order as input ``df``, with columns:
            ``rank_median``, ``rank_p5``, ``rank_p95``, ``rank_mean``,
            ``rank_std``, ``ASCI_median``, ``ASCI_p5``, ``ASCI_p95``, plus one
            ``prob_top{k}`` column per ``k`` in ``top_k``.
        """
        if n_samples < 1:
            raise ValueError("n_samples must be ≥ 1")
        if sigma < 0:
            raise ValueError("sigma must be ≥ 0")
        self._validate_top_k(top_k)

        rng = np.random.default_rng(seed)
        base = np.asarray(self._calculator.config.default_weights, dtype=float)
        n_cat = len(self._df)

        rank_samples = np.empty((n_samples, n_cat), dtype=float)
        asci_samples = np.empty((n_samples, n_cat), dtype=float)

        for i in range(n_samples):
            w = self._sample_weights(rng, base, sigma)
            asci = self._calculator.asci_score(self._df, weights=tuple(w))
            asci_samples[i] = asci
            # rank descending; NaN ASCI gets max rank
            rank_samples[i] = self._rank_with_nan_last(asci, rng)

        return self._summarise(rank_samples, asci_samples, top_k=top_k)

    # ------------------------------------------------------------------
    # Descriptor-uncertainty bootstrap
    # ------------------------------------------------------------------

    def descriptor_uncertainty_bootstrap(
        self,
        n_samples: int = 1000,
        *,
        seed: int | None = None,
        top_k: tuple[int, ...] = (),
    ) -> pd.DataFrame:
        """Bootstrap rank distributions under descriptor-value uncertainty.

        For each descriptor with a non-empty ``uncertainty_column``, the
        per-row σ values are read from the dataframe and the descriptor is
        perturbed independently per catalyst and per draw: by
        :math:`\\mathcal{N}(0, \\sigma_i)` in general, and log-normally with
        mean :math:`x_i` and standard deviation :math:`\\sigma_i` when the
        descriptor is scored on a log scale (``*_log`` scorers), so prices
        and rates stay positive. Descriptors without a σ-column, and guard
        descriptors, are not perturbed. A missing σ for a row whose value is
        defined raises an error rather than being read as zero.

        Parameters
        ----------
        n_samples : int, optional
            Number of bootstrap iterations. Default 1000.
        seed : int | None, optional
            Seed for reproducibility.

        Returns
        -------
        pandas.DataFrame
            Same row order as input ``df``, with the same summary columns
            as :meth:`weight_bootstrap`.

        Raises
        ------
        ValueError
            If no descriptor in the config has an ``uncertainty_column``,
            or a referenced σ-column is missing from ``df``.
        """
        if n_samples < 1:
            raise ValueError("n_samples must be ≥ 1")
        self._validate_top_k(top_k)
        rng = np.random.default_rng(seed)
        cfg = self._calculator.config

        sigma_cols = cfg.all_uncertainty_columns()
        if not sigma_cols:
            raise ValueError(
                "no descriptor has an uncertainty_column; nothing to bootstrap"
            )
        missing = set(sigma_cols) - set(self._df.columns)
        if missing:
            raise ValueError(
                f"σ columns not in dataframe: {sorted(missing)}"
            )

        # Map descriptor.name → uncertainty_column for every descriptor that has one
        descriptor_sigma_map: dict[str, str] = {}
        for pillar in cfg.pillars.values():
            for d in pillar.descriptors:
                if d.uncertainty_column:
                    descriptor_sigma_map[d.name] = d.uncertainty_column

        # Pre-extract base values and σ arrays for performance
        bases: dict[str, np.ndarray] = {
            name: self._df[name].to_numpy(dtype=float, na_value=np.nan)
            for name in descriptor_sigma_map
        }
        sigmas: dict[str, np.ndarray] = {
            name: self._df[col].to_numpy(dtype=float, na_value=np.nan)
            for name, col in descriptor_sigma_map.items()
        }
        log_scored = {
            d.name
            for pillar in cfg.pillars.values()
            for d in pillar.descriptors
            if d.name in descriptor_sigma_map and d.scoring.endswith("_log")
        }
        # Sanity: σ must be ≥ 0, and defined wherever the value is defined
        for name, s in sigmas.items():
            if (s < 0).any():
                raise ValueError(
                    f"σ column for descriptor {name!r} contains negative values"
                )
            undefined = np.isnan(s) & ~np.isnan(bases[name])
            if undefined.any():
                raise ValueError(
                    f"σ column {descriptor_sigma_map[name]!r} for descriptor "
                    f"{name!r} is missing for {int(undefined.sum())} row(s) with a "
                    "defined value; fill it explicitly (0 means known exactly)"
                )
            sigmas[name] = np.nan_to_num(s, nan=0.0)
        # Log-normal parameters for strictly positive, log-scored descriptors
        lognorm: dict[str, np.ndarray] = {}
        for name in log_scored:
            x = bases[name]
            with np.errstate(divide="ignore", invalid="ignore"):
                cv = np.where(x > 0, sigmas[name] / x, np.nan)
            lognorm[name] = np.sqrt(np.log1p(cv * cv))

        n_cat = len(self._df)
        rank_samples = np.empty((n_samples, n_cat), dtype=float)
        asci_samples = np.empty((n_samples, n_cat), dtype=float)

        # Build perturbed dataframe in-place for each iteration
        df_work = self._df.copy()
        for i in range(n_samples):
            for name, base in bases.items():
                z = rng.standard_normal(n_cat)
                if name in lognorm:
                    s_ln = lognorm[name]
                    df_work[name] = base * np.exp(s_ln * z - 0.5 * s_ln * s_ln)
                else:
                    df_work[name] = base + z * sigmas[name]
            asci = self._calculator.asci_score(df_work)
            asci_samples[i] = asci
            rank_samples[i] = self._rank_with_nan_last(asci, rng)

        return self._summarise(rank_samples, asci_samples, top_k=top_k)

    # ------------------------------------------------------------------
    # Scoring-range bootstrap
    # ------------------------------------------------------------------

    def scoring_range_bootstrap(
        self,
        n_samples: int = 1000,
        *,
        sigma: float = 0.10,
        params_to_perturb: tuple[str, ...] = ("x_min", "x_max"),
        seed: int | None = None,
        top_k: tuple[int, ...] = (),
    ) -> pd.DataFrame:
        """Bootstrap rank distributions under perturbations of scoring-function range parameters.

        For each of ``n_samples`` iterations, every non-zero descriptor
        parameter whose name appears in ``params_to_perturb`` is multiplied
        by an independent factor :math:`\\exp(\\mathcal{N}(-\\sigma^2/2, \\sigma))`,
        whose mean is 1 (no drift of the nominal range). Parameters equal to
        zero cannot be scaled; they are left unchanged and a warning names
        them. Guard descriptors are not perturbed. Draws that give an invalid
        range (``x_max <= x_min``) are redrawn up to 16 times, after which the
        nominal configuration is used; the number of such fallbacks is
        stored in ``result.attrs["n_fallback"]``.

        Parameters
        ----------
        n_samples : int, optional
            Number of bootstrap iterations. Default 1000.
        sigma : float, optional
            Standard deviation of the log-normal multiplier applied to
            each perturbed parameter. ``0.10`` (≈ 10 % relative shift)
            is a reasonable default.
        params_to_perturb : tuple of str, optional
            Names of descriptor ``params`` keys to perturb. Default
            ``("x_min", "x_max")``. Other useful choices include
            ``("sigma",)`` for volcano width or ``("tau",)`` for
            Pourbaix decay timescale.
        seed : int | None, optional
            Seed for reproducibility.

        Returns
        -------
        pandas.DataFrame
            Same row order as input ``df``, with the same summary columns
            as :meth:`weight_bootstrap`.

        Raises
        ------
        ValueError
            If no descriptor in the config has any of the target params,
            or if ``sigma < 0`` or ``n_samples < 1``.
        """
        if n_samples < 1:
            raise ValueError("n_samples must be ≥ 1")
        if sigma < 0:
            raise ValueError("sigma must be ≥ 0")
        self._validate_top_k(top_k)

        rng = np.random.default_rng(seed)
        cfg = self._calculator.config

        has_target = any(
            k in d.params
            for pillar in cfg.pillars.values()
            for d in pillar.descriptors
            for k in params_to_perturb
        )
        if not has_target:
            raise ValueError(
                f"no descriptor has params matching {params_to_perturb}; "
                f"nothing to perturb"
            )

        zero_params = sorted(
            f"{d.name}.{k}"
            for pillar in cfg.pillars.values()
            for d in pillar.descriptors
            for k in params_to_perturb
            if k in d.params and isinstance(d.params[k], int | float) and d.params[k] == 0
        )
        if zero_params and sigma > 0:
            warnings.warn(
                "parameters equal to zero cannot be scaled and are not perturbed: "
                + ", ".join(zero_params),
                stacklevel=2,
            )

        n_cat = len(self._df)
        rank_samples = np.empty((n_samples, n_cat), dtype=float)
        asci_samples = np.empty((n_samples, n_cat), dtype=float)
        n_fallback = 0

        for i in range(n_samples):
            perturbed_cfg = self._perturb_scoring_ranges(
                rng, cfg, params_to_perturb, sigma
            )
            if perturbed_cfg is cfg and sigma > 0:
                n_fallback += 1
            calc = ASCICalculator(perturbed_cfg)
            asci = calc.asci_score(self._df)
            asci_samples[i] = asci
            rank_samples[i] = self._rank_with_nan_last(asci, rng)

        out = self._summarise(rank_samples, asci_samples, top_k=top_k)
        out.attrs["n_fallback"] = n_fallback
        return out

    @staticmethod
    def _perturb_scoring_ranges(
        rng: np.random.Generator,
        cfg: Any,
        params_to_perturb: tuple[str, ...],
        sigma: float,
    ) -> Any:
        """Build a copy of ``cfg`` with log-normal noise on the target params.

        Retries (up to 16 times) if the perturbation produces an invalid
        combo (e.g. ``x_max ≤ x_min``). Falls back to the original config
        if all retries fail.
        """
        if sigma == 0:
            return cfg

        for _ in range(16):
            new_pillars: dict[str, Any] = {}
            valid = True

            for pname, pillar in cfg.pillars.items():
                new_descs = []
                for d in pillar.descriptors:
                    p = dict(d.params)
                    touched = False
                    for key in params_to_perturb:
                        if key in p and isinstance(p[key], int | float) and p[key] != 0:
                            # Mean-preserving log-normal multiplier:
                            # E[exp(N(-σ²/2, σ))] = 1, so perturbed ranges stay
                            # centred on the nominal value (no upward drift).
                            p[key] = float(p[key]) * float(
                                np.exp(rng.normal(-0.5 * sigma * sigma, sigma))
                            )
                            touched = True
                    if touched:
                        if (
                            "x_min" in p
                            and "x_max" in p
                            and p["x_max"] <= p["x_min"]
                        ):
                            valid = False
                            break
                        for pk in ("sigma", "tau", "k"):
                            if pk in p and p[pk] <= 0:
                                valid = False
                                break
                        if not valid:
                            break
                        new_descs.append(replace(d, params=p))
                    else:
                        new_descs.append(d)

                if not valid:
                    break
                new_pillars[pname] = replace(
                    pillar, descriptors=tuple(new_descs)
                )

            if valid and len(new_pillars) == len(cfg.pillars):
                return replace(cfg, pillars=new_pillars)

        return cfg

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _sample_weights(
        rng: np.random.Generator, base: np.ndarray, sigma: float
    ) -> np.ndarray:
        """Gaussian perturbation around ``base`` with sigma σ, clipped to ≥0,
        renormalised. If all perturbed entries collapse to 0, fall back to
        ``base`` (rare but possible for small sigma)."""
        if sigma == 0:
            return base.copy()
        for _ in range(8):  # bounded retry on degenerate samples
            perturbed = base + rng.normal(0.0, sigma, size=base.shape)
            perturbed = np.clip(perturbed, 0.0, None)
            total = perturbed.sum()
            if total > 0:
                return perturbed / total
        # Degenerate: return base
        return base.copy()

    @staticmethod
    def _validate_top_k(top_k: tuple[int, ...]) -> None:
        """Reject non-positive rank thresholds; k must index a real position."""
        for k in top_k:
            if int(k) < 1:
                raise ValueError(f"top_k entries must be ≥ 1, got {k}")

    @staticmethod
    def _rank_with_nan_last(
        asci: np.ndarray, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        """1-based ordinal descending rank within one draw.

        Exact ties are broken uniformly at random (a random permutation
        before a stable sort), so ranks are a permutation of 1..n. Undefined
        (NaN) scores are placed after all defined ones."""
        a = np.asarray(asci, dtype=float)
        n = a.size
        perm = rng.permutation(n) if rng is not None else np.arange(n)
        key = np.where(np.isnan(a[perm]), np.inf, -a[perm])
        order = perm[np.argsort(key, kind="stable")]
        ranks = np.empty(n, dtype=float)
        ranks[order] = np.arange(1, n + 1, dtype=float)
        return ranks

    @staticmethod
    def _summarise(
        rank_samples: np.ndarray,
        asci_samples: np.ndarray,
        top_k: tuple[int, ...] = (),
    ) -> pd.DataFrame:
        """Reduce the per-sample rank and ASCI arrays to per-catalyst summaries.

        With ``top_k`` set, also report ``prob_top{k}`` for each k: the fraction
        of bootstrap samples in which the catalyst ranked within the best k.
        This is the selection probability a synthesis or active-learning loop
        actually acts on - how often a candidate survives in the top k once the
        weight, descriptor, or scoring-range uncertainty is propagated, rather
        than a single point rank that hides that spread.
        """
        with warnings.catch_warnings():
            # All-NaN slices in nanmedian/nanpercentile warn - suppress
            warnings.simplefilter("ignore", category=RuntimeWarning)
            out = pd.DataFrame(
                {
                    "rank_median": np.nanmedian(rank_samples, axis=0),
                    "rank_p5": np.nanpercentile(rank_samples, 5, axis=0),
                    "rank_p95": np.nanpercentile(rank_samples, 95, axis=0),
                    "rank_mean": np.nanmean(rank_samples, axis=0),
                    "rank_std": np.nanstd(rank_samples, axis=0),
                    "ASCI_median": np.nanmedian(asci_samples, axis=0),
                    "ASCI_p5": np.nanpercentile(asci_samples, 5, axis=0),
                    "ASCI_p95": np.nanpercentile(asci_samples, 95, axis=0),
                }
            )
            defined = ~np.isnan(asci_samples)
            out["frac_nan"] = 1.0 - np.mean(defined, axis=0)
            # A draw counts as a top-k hit only if the candidate's score was
            # defined in that draw and its ordinal rank is at most k.
            for k in top_k:
                out[f"prob_top{int(k)}"] = np.mean(
                    defined & (rank_samples <= int(k)), axis=0
                )
        return out
