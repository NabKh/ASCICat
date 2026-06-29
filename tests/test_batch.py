"""Unit + integration tests for ``ascicat.batch``."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ascicat.batch import (
    BatchConfig,
    BatchJob,
    BatchRunner,
    JobResult,
    run_batch,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def her_csv(tmp_path: Path, synthetic_her_dataset: pd.DataFrame) -> Path:
    p = tmp_path / "her.csv"
    synthetic_her_dataset.to_csv(p, index=False)
    return p


@pytest.fixture
def orr_csv(tmp_path: Path) -> Path:
    df = pd.DataFrame(
        {
            "name": ["Pt", "Pd", "Au", "Ag"],
            "element": ["Pt", "Pd", "Au", "Ag"],
            "dG_OH": [0.86, 0.95, 0.40, 0.55],
            "dG_OH_sigma": [0.05, 0.05, 0.10, 0.10],
            "surface_energy": [2.49, 2.00, 1.51, 1.20],
            "dG_pbx_at_0.85V_pH0": [0.00, 0.05, 0.00, 0.10],
            "cost_USD_per_kg": [32_000.0, 50_000.0, 75_000.0, 800.0],
            "HHI": [6800, 6800, 1200, 1500],
            "is_us_critical_2025": [1, 1, 0, 0],
        }
    )
    p = tmp_path / "orr.csv"
    df.to_csv(p, index=False)
    return p


# ---------------------------------------------------------------------------
# BatchJob validation
# ---------------------------------------------------------------------------


class TestBatchJob:
    def test_minimal_construction(self, tmp_path):
        job = BatchJob(label="x", input=tmp_path / "x.csv", reaction="HER")
        assert job.label == "x"
        assert isinstance(job.input, Path)

    def test_requires_reaction_or_config(self, tmp_path):
        with pytest.raises(ValueError, match="reaction.*config"):
            BatchJob(label="x", input=tmp_path / "x.csv")

    def test_reaction_and_config_mutually_exclusive(self, tmp_path):
        with pytest.raises(ValueError, match="mutually exclusive"):
            BatchJob(
                label="x",
                input=tmp_path / "x.csv",
                reaction="HER",
                config=tmp_path / "c.yaml",
            )

    def test_weights_must_be_three(self, tmp_path):
        with pytest.raises(ValueError):
            BatchJob(
                label="x",
                input=tmp_path / "x.csv",
                reaction="HER",
                weights=(0.5, 0.5),  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# BatchConfig.from_dict
# ---------------------------------------------------------------------------


class TestBatchConfigFromDict:
    def test_minimal(self):
        cfg = BatchConfig.from_dict(
            {
                "jobs": [
                    {"label": "j1", "reaction": "HER", "input": "her.csv"},
                ]
            }
        )
        assert len(cfg.jobs) == 1
        assert cfg.jobs[0].label == "j1"
        assert cfg.default_output_dir == Path("batch_results")

    def test_default_weights_propagate(self):
        cfg = BatchConfig.from_dict(
            {
                "default_weights": [0.5, 0.3, 0.2],
                "jobs": [
                    {"label": "j1", "reaction": "HER", "input": "her.csv"},
                ],
            }
        )
        assert cfg.default_weights == (0.5, 0.3, 0.2)
        # Job inherited the default
        assert cfg.jobs[0].weights == (0.5, 0.3, 0.2)

    def test_per_job_weights_override(self):
        cfg = BatchConfig.from_dict(
            {
                "default_weights": [0.5, 0.3, 0.2],
                "jobs": [
                    {
                        "label": "j1",
                        "reaction": "HER",
                        "input": "her.csv",
                        "weights": [1.0, 0.0, 0.0],
                    },
                ],
            }
        )
        assert cfg.jobs[0].weights == (1.0, 0.0, 0.0)

    def test_default_output_dir(self):
        cfg = BatchConfig.from_dict(
            {
                "default_output_dir": "out/",
                "jobs": [
                    {"label": "j1", "reaction": "HER", "input": "her.csv"},
                ],
            }
        )
        assert cfg.default_output_dir == Path("out/")

    def test_empty_jobs_rejected(self):
        with pytest.raises(ValueError, match="non-empty"):
            BatchConfig.from_dict({"jobs": []})

    def test_missing_jobs_rejected(self):
        with pytest.raises(ValueError):
            BatchConfig.from_dict({"default_weights": [0.5, 0.3, 0.2]})

    def test_default_weights_wrong_length(self):
        with pytest.raises(ValueError):
            BatchConfig.from_dict(
                {
                    "default_weights": [0.5, 0.5],
                    "jobs": [
                        {"label": "j1", "reaction": "HER", "input": "her.csv"},
                    ],
                }
            )


# ---------------------------------------------------------------------------
# BatchConfig.from_path (JSON file)
# ---------------------------------------------------------------------------


def test_from_path_round_trip(tmp_path: Path):
    cfg_dict = {
        "jobs": [
            {"label": "her", "reaction": "HER", "input": "her.csv"},
        ]
    }
    p = tmp_path / "batch.json"
    p.write_text(json.dumps(cfg_dict), encoding="utf-8")
    cfg = BatchConfig.from_path(p)
    assert len(cfg.jobs) == 1


# ---------------------------------------------------------------------------
# Runner - single + multi job
# ---------------------------------------------------------------------------


def test_runner_single_job(tmp_path: Path, her_csv: Path):
    cfg = BatchConfig.from_dict(
        {
            "default_output_dir": str(tmp_path / "out"),
            "jobs": [
                {"label": "her", "reaction": "HER", "input": str(her_csv)},
            ],
        }
    )
    results = BatchRunner(cfg).run()
    assert len(results) == 1
    r = results[0]
    assert isinstance(r, JobResult)
    assert r.reaction == "HER"
    assert r.n_total == 6
    assert r.n_finite >= 1
    assert r.ranked_csv is not None and r.ranked_csv.is_file()
    # Master summary written
    master = tmp_path / "out" / "batch_summary.csv"
    assert master.is_file()
    summary_df = pd.read_csv(master)
    assert "label" in summary_df.columns
    assert summary_df.iloc[0]["label"] == "her"


def test_runner_two_jobs(tmp_path: Path, her_csv: Path, orr_csv: Path):
    cfg = BatchConfig.from_dict(
        {
            "default_output_dir": str(tmp_path / "out"),
            "default_weights": [0.4, 0.4, 0.2],
            "jobs": [
                {"label": "her", "reaction": "HER", "input": str(her_csv)},
                {"label": "orr", "reaction": "ORR", "input": str(orr_csv)},
            ],
        }
    )
    results = BatchRunner(cfg).run()
    assert {r.label for r in results} == {"her", "orr"}
    assert all(r.ranked_csv is not None and r.ranked_csv.is_file() for r in results)
    master = pd.read_csv(tmp_path / "out" / "batch_summary.csv")
    assert len(master) == 2


def test_runner_with_analysis(tmp_path: Path, her_csv: Path):
    cfg = BatchConfig.from_dict(
        {
            "default_output_dir": str(tmp_path / "out"),
            "generate_analysis": True,
            "jobs": [
                {"label": "her", "reaction": "HER", "input": str(her_csv)},
            ],
        }
    )
    results = BatchRunner(cfg).run()
    r = results[0]
    assert r.summary_json is not None and r.summary_json.is_file()
    assert r.pareto_csv is not None and r.pareto_csv.is_file()
    loaded = json.loads(r.summary_json.read_text(encoding="utf-8"))
    assert loaded["reaction"] == "HER"


# ---------------------------------------------------------------------------
# JobResult record
# ---------------------------------------------------------------------------


def test_jobresult_as_record_keys(tmp_path: Path, her_csv: Path):
    cfg = BatchConfig.from_dict(
        {
            "default_output_dir": str(tmp_path / "out"),
            "jobs": [
                {"label": "her", "reaction": "HER", "input": str(her_csv)},
            ],
        }
    )
    [r] = BatchRunner(cfg).run()
    record = r.as_record()
    for k in (
        "label", "reaction", "n_total", "n_finite", "top_label",
        "top_ASCI", "mean_ASCI", "ranked_csv",
    ):
        assert k in record


# ---------------------------------------------------------------------------
# run_batch convenience
# ---------------------------------------------------------------------------


def test_run_batch_top_level(tmp_path: Path, her_csv: Path):
    cfg_dict = {
        "default_output_dir": str(tmp_path / "out"),
        "jobs": [
            {"label": "her", "reaction": "HER", "input": str(her_csv)},
        ],
    }
    p = tmp_path / "batch.json"
    p.write_text(json.dumps(cfg_dict), encoding="utf-8")
    results = run_batch(p)
    assert len(results) == 1
    assert results[0].reaction == "HER"
