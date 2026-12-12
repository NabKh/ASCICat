"""ASCICat - Activity · Stability · Cost integrated catalyst discovery.

Public API. The canonical import path is::

    from ascicat import (
        DescriptorSpec, PillarSpec, ReactionConfig,
        ScoringRegistry, PillarAggregator,
        ASCICalculator, upgrade_legacy_config,
        get_default_config, list_reactions,
        SensitivityAnalyzer,
        ResultsVisualizer, ResultsAnalyzer,
        BatchRunner, BatchConfig, BatchJob,
    )

Each built-in default records its provenance in the descriptor's
``references`` and ``description`` fields: values taken from the
literature carry the reference, and ASCICat's own design choices are
labelled as such. Inspect at runtime via
``cfg.activity.descriptors[0].references``.

Citation
--------
See ``CITATION.cff`` at the repository root. The CLI shortcut
``ascicat cite`` prints both the BibTeX and a plain-text form.
"""

from __future__ import annotations

from ascicat.aggregator import PillarAggregator
from ascicat.analyze import (
    DEFAULT_WEIGHT_SCENARIOS,
    ResultsAnalyzer,
    critic_weights,
    crowding_distance,
    entropy_weights,
    hypervolume,
    pareto_optimal_mask,
)
from ascicat.batch import BatchConfig, BatchJob, BatchRunner, JobResult, run_batch
from ascicat.calculator import ASCICalculator
from ascicat.corrections import (
    che_free_energy,
    oxygen_chemical_potential_from_water,
)
from ascicat.descriptors import (
    faradaic_efficiency_descriptor,
    selectivity_descriptor,
    selectivity_margin,
    synthesizability_descriptor,
)
from ascicat.legacy import upgrade_legacy_config
from ascicat.reactions import get_default_config, list_reactions
from ascicat.scoring_registry import ScoringRegistry
from ascicat.select import select_batch
from ascicat.sensitivity import SensitivityAnalyzer
from ascicat.spec import (
    PILLAR_NAMES,
    VALID_DIRECTIONS,
    DescriptorSpec,
    PillarSpec,
    ReactionConfig,
)
from ascicat.viz import PILLAR_COLORS, ResultsVisualizer, render_panel_set

__version__ = "1.0.0"

__all__ = [
    "__version__",
    # spec
    "PILLAR_NAMES",
    "VALID_DIRECTIONS",
    "DescriptorSpec",
    "PillarSpec",
    "ReactionConfig",
    # core
    "ScoringRegistry",
    "PillarAggregator",
    "ASCICalculator",
    # legacy
    "upgrade_legacy_config",
    # reactions
    "get_default_config",
    "list_reactions",
    # uncertainty
    "SensitivityAnalyzer",
    # batch selection
    "select_batch",
    # DFT reference corrections
    "che_free_energy",
    "oxygen_chemical_potential_from_water",
    # descriptor builders
    "selectivity_margin",
    "selectivity_descriptor",
    "faradaic_efficiency_descriptor",
    "synthesizability_descriptor",
    # visualization
    "PILLAR_COLORS",
    "ResultsVisualizer",
    "render_panel_set",
    # analysis
    "DEFAULT_WEIGHT_SCENARIOS",
    "ResultsAnalyzer",
    "pareto_optimal_mask",
    "hypervolume",
    "crowding_distance",
    "entropy_weights",
    "critic_weights",
    # batch
    "BatchConfig",
    "BatchJob",
    "BatchRunner",
    "JobResult",
    "run_batch",
]
