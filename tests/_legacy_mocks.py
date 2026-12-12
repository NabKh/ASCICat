"""Duck-typed mocks of legacy single-descriptor configs, for adapter tests.

The legacy adapter (`upgrade_legacy_config`) is duck-typed on attribute
access: it does not import any specific legacy package. Tests therefore
construct lightweight dataclass mocks here with the same fields the
adapter reads, and use them to exercise every code path without
depending on an external installation.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LegacyReactionConfigMock:
    """Mirrors the public fields of a legacy single-descriptor ``ReactionConfig``."""

    name: str
    pathway: str | None
    activity_descriptor: str
    optimal_energy: float
    activity_width: float
    stability_range: tuple[float, float]
    cost_range: tuple[float, float]
    default_weights: tuple[float, float, float] = (0.33, 0.33, 0.34)
    description: str = ""
    references: tuple[str, ...] = field(default_factory=tuple)


def legacy_her_mock() -> LegacyReactionConfigMock:
    """A legacy single-descriptor HER config (electronic ΔE_H, apex -0.27 eV)."""
    return LegacyReactionConfigMock(
        name="HER",
        pathway="H_adsorption",
        activity_descriptor="DFT_ads_E",
        optimal_energy=-0.27,
        activity_width=0.15,
        stability_range=(0.1, 5.0),
        cost_range=(1.0, 200_000.0),
        default_weights=(0.33, 0.33, 0.34),
        description="HER (legacy default)",
        references=(
            "Greeley, J. et al. Nat. Mater. 5, 909 (2006)",
            "Nørskov, J. K. et al. J. Electrochem. Soc. 152, J23 (2005)",
        ),
    )


def legacy_co2rr_co_mock() -> LegacyReactionConfigMock:
    """A legacy CO2RR-to-CO single-descriptor config."""
    return LegacyReactionConfigMock(
        name="CO2RR",
        pathway="CO",
        activity_descriptor="DFT_ads_E",
        optimal_energy=-0.67,
        activity_width=0.15,
        stability_range=(0.20, 2.80),
        cost_range=(1.0, 200_000.0),
    )


def legacy_co2rr_cocoh_mock() -> LegacyReactionConfigMock:
    """A legacy CO2RR-to-formate (HCOOH pathway) single-descriptor config."""
    return LegacyReactionConfigMock(
        name="CO2RR",
        pathway="COCOH",
        activity_descriptor="DFT_ads_E",
        optimal_energy=-0.32,
        activity_width=0.15,
        stability_range=(0.20, 2.80),
        cost_range=(1.0, 200_000.0),
    )
