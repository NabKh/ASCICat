"""Batch processing - run ASCICat over multiple datasets via a JSON config.

A batch config is a JSON file with this schema::

    {
        "default_weights": [0.40, 0.40, 0.20],     # optional - applied to
                                                   # every job that omits weights
        "default_output_dir": "results/batch/",    # optional
        "default_formats": ["png", "pdf"],         # optional - for figures
        "generate_figures": true,                  # optional - default false
        "generate_analysis": true,                 # optional - default false
        "jobs": [
            {
                "label": "HER_acid",               # optional - defaults to N
                "reaction": "HER",                 # required: built-in name
                "pathway": null,                   # optional
                "input": "data/HER.csv",           # required: path to input
                "output": "results/HER/",          # optional - overrides default
                "weights": [0.50, 0.30, 0.20],     # optional - overrides default
                "config": "configs/custom.yaml"    # optional - overrides reaction
            },
            ...
        ]
    }

Each job runs the rank pipeline; if ``generate_figures`` is true, the
4-panel figure set is rendered into ``<output>/figures/``; if
``generate_analysis`` is true, a summary JSON and Pareto-front CSV are
written into ``<output>/``. A master ``batch_summary.csv`` is written to
``default_output_dir`` aggregating top-1 catalyst and headline stats per
job.

Runs through the same calculator the library uses and the same table
I/O readers as the CLI module.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ascicat.analyze import ResultsAnalyzer
from ascicat.calculator import ASCICalculator
from ascicat.reactions import get_default_config
from ascicat.spec import ReactionConfig

# ---------------------------------------------------------------------------
# I/O helpers (small, self-contained - kept independent of cli.py so this
# module is importable from notebooks without dragging in argparse).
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


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix not in _READERS:
        raise ValueError(
            f"unsupported input format {suffix!r} for {path}; "
            f"supported: {sorted(_READERS)}"
        )
    return _READERS[suffix](path)


def _write_table(df: pd.DataFrame, path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix not in _WRITERS:
        raise ValueError(
            f"unsupported output format {suffix!r} for {path}; "
            f"supported: {sorted(_WRITERS)}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    _WRITERS[suffix](df, path)


# ---------------------------------------------------------------------------
# Job + config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BatchJob:
    """One job in a batch run.

    Either ``reaction`` (a built-in name) or ``config`` (a YAML file path)
    must be set. ``output`` defaults to ``<default_output_dir>/<label>/``;
    ``weights`` defaults to the batch-level ``default_weights`` if any.
    """

    label: str
    input: Path
    reaction: str | None = None
    pathway: str | None = None
    config: Path | None = None
    output: Path | None = None
    weights: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.reaction is None and self.config is None:
            raise ValueError(
                f"batch job {self.label!r}: must specify 'reaction' or 'config'"
            )
        if self.reaction is not None and self.config is not None:
            raise ValueError(
                f"batch job {self.label!r}: 'reaction' and 'config' are mutually exclusive"
            )
        self.input = Path(self.input)
        if self.config is not None:
            self.config = Path(self.config)
        if self.output is not None:
            self.output = Path(self.output)
        if self.weights is not None:
            w = tuple(float(x) for x in self.weights)
            if len(w) != 3:
                raise ValueError(
                    f"batch job {self.label!r}: 'weights' must have 3 entries, "
                    f"got {len(w)}"
                )
            self.weights = w  # type: ignore[assignment]

    def resolve_config(self) -> ReactionConfig:
        if self.config is not None:
            return ReactionConfig.from_yaml(self.config.read_text(encoding="utf-8"))
        return get_default_config(self.reaction, self.pathway)


@dataclass
class BatchConfig:
    """Parsed batch JSON config."""

    jobs: list[BatchJob]
    default_output_dir: Path = field(default_factory=lambda: Path("batch_results"))
    default_weights: tuple[float, float, float] | None = None
    default_formats: tuple[str, ...] = ("png", "pdf")
    generate_figures: bool = False
    generate_analysis: bool = False

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BatchConfig:
        if "jobs" not in d or not isinstance(d["jobs"], list) or len(d["jobs"]) == 0:
            raise ValueError(
                "batch config must contain a non-empty 'jobs' array"
            )

        default_dir = Path(d.get("default_output_dir", "batch_results"))
        dw_raw = d.get("default_weights")
        default_weights = (
            tuple(float(x) for x in dw_raw) if dw_raw is not None else None
        )
        if default_weights is not None and len(default_weights) != 3:
            raise ValueError("default_weights must have 3 entries")

        formats = tuple(d.get("default_formats", ("png", "pdf")))

        jobs: list[BatchJob] = []
        for i, raw in enumerate(d["jobs"]):
            label = str(raw.get("label", f"job{i + 1}"))
            output = raw.get("output")
            output_path = Path(output) if output is not None else default_dir / label
            weights_raw = raw.get("weights")
            if weights_raw is None and default_weights is not None:
                weights_raw = default_weights
            jobs.append(
                BatchJob(
                    label=label,
                    input=Path(raw["input"]),
                    reaction=raw.get("reaction"),
                    pathway=raw.get("pathway"),
                    config=raw.get("config"),
                    output=output_path,
                    weights=tuple(float(x) for x in weights_raw)
                    if weights_raw is not None
                    else None,
                )
            )

        return cls(
            jobs=jobs,
            default_output_dir=default_dir,
            default_weights=default_weights,
            default_formats=formats,
            generate_figures=bool(d.get("generate_figures", False)),
            generate_analysis=bool(d.get("generate_analysis", False)),
        )

    @classmethod
    def from_path(cls, path: str | Path) -> BatchConfig:
        text = Path(path).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(text))


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


@dataclass
class JobResult:
    label: str
    reaction: str
    pathway: str | None
    n_total: int
    n_finite: int
    top_label: str
    top_asci: float
    mean_asci: float
    output_dir: Path
    figures_dir: Path | None = None
    summary_json: Path | None = None
    pareto_csv: Path | None = None
    ranked_csv: Path | None = None

    def as_record(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "reaction": self.reaction,
            "pathway": self.pathway,
            "n_total": self.n_total,
            "n_finite": self.n_finite,
            "top_label": self.top_label,
            "top_ASCI": self.top_asci,
            "mean_ASCI": self.mean_asci,
            "output_dir": str(self.output_dir),
            "figures_dir": str(self.figures_dir) if self.figures_dir else "",
            "summary_json": str(self.summary_json) if self.summary_json else "",
            "pareto_csv": str(self.pareto_csv) if self.pareto_csv else "",
            "ranked_csv": str(self.ranked_csv) if self.ranked_csv else "",
        }


class BatchRunner:
    """Run every job in a :class:`BatchConfig` and aggregate a summary."""

    def __init__(self, config: BatchConfig) -> None:
        self.config = config

    def run(self) -> list[JobResult]:
        results: list[JobResult] = []
        for job in self.config.jobs:
            results.append(self._run_one(job))
        # Master summary
        summary_df = pd.DataFrame.from_records([r.as_record() for r in results])
        master = self.config.default_output_dir / "batch_summary.csv"
        master.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(master, index=False)
        return results

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _run_one(self, job: BatchJob) -> JobResult:
        cfg = job.resolve_config()
        df = _read_table(job.input)
        calc = ASCICalculator(cfg)
        ranked = calc.rank(df, weights=job.weights, include_descriptor_scores=True)

        out_dir = (job.output or self.config.default_output_dir / job.label)
        out_dir.mkdir(parents=True, exist_ok=True)

        ranked_csv = out_dir / f"{job.label}_ranked.csv"
        _write_table(ranked, ranked_csv)

        figures_dir: Path | None = None
        summary_json: Path | None = None
        pareto_csv: Path | None = None

        if self.config.generate_figures:
            try:
                from ascicat.viz import ResultsVisualizer

                viz = ResultsVisualizer(ranked, cfg)
                figures_dir = out_dir / "figures"
                viz.generate_publication_figures(
                    figures_dir,
                    formats=self.config.default_formats,
                )
            except ImportError:
                # matplotlib not available - figures are optional.
                figures_dir = None

        if self.config.generate_analysis:
            an = ResultsAnalyzer(ranked, cfg)
            summary_json = an.write_summary_json(out_dir / f"{job.label}_summary.json")
            pareto = an.pareto_optimal()
            pareto_csv = out_dir / f"{job.label}_pareto.csv"
            _write_table(pareto, pareto_csv)

        # Top-1 stats
        finite = ranked["ASCI_score"].dropna()
        if len(finite) > 0:
            idx = int(finite.idxmax())
            top_row = ranked.loc[idx]
            for label_col in ("name", "symbol", "element", "catalyst", "formula"):
                if label_col in ranked.columns:
                    top_label = str(top_row[label_col])
                    break
            else:
                top_label = f"row{idx}"
            top_asci = float(top_row["ASCI_score"])
            mean_asci = float(finite.mean())
        else:
            top_label = ""
            top_asci = float("nan")
            mean_asci = float("nan")

        return JobResult(
            label=job.label,
            reaction=cfg.name,
            pathway=cfg.pathway,
            n_total=int(len(ranked)),
            n_finite=int(len(finite)),
            top_label=top_label,
            top_asci=top_asci,
            mean_asci=mean_asci,
            output_dir=out_dir,
            figures_dir=figures_dir,
            summary_json=summary_json,
            pareto_csv=pareto_csv,
            ranked_csv=ranked_csv,
        )


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------


def run_batch(config_path: str | Path) -> list[JobResult]:
    """Read a batch JSON config and run every job. Returns the per-job results."""
    cfg = BatchConfig.from_path(config_path)
    return BatchRunner(cfg).run()


__all__ = [
    "BatchConfig",
    "BatchJob",
    "BatchRunner",
    "JobResult",
    "run_batch",
]
