"""Smoke tests for the package skeleton - verifies imports work."""

from __future__ import annotations


def test_package_imports() -> None:
    import ascicat

    assert ascicat.__version__ == "1.0.0"


def test_subpackages_import() -> None:
    import ascicat.prices  # noqa: F401
    import ascicat.reactions  # noqa: F401


def test_public_api_scoring_registry() -> None:
    from ascicat import ScoringRegistry

    assert "volcano_linear" in ScoringRegistry


def test_public_api_aggregator_registry() -> None:
    from ascicat import PillarAggregator

    assert "weighted_sum" in PillarAggregator


def test_public_api_specs() -> None:
    from ascicat import DescriptorSpec, PillarSpec, ReactionConfig  # noqa: F401


def test_public_api_calculator_and_legacy() -> None:
    from ascicat import ASCICalculator, upgrade_legacy_config  # noqa: F401


def test_public_api_reactions() -> None:
    from ascicat import get_default_config, list_reactions

    pairs = list_reactions()
    assert len(pairs) >= 9
    cfg = get_default_config("HER")
    assert cfg.name == "HER"
