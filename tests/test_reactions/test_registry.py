"""Tests for the built-in reaction-defaults registry.

For each registered (reaction, pathway) pair, verify that:

1. The factory constructs a valid :class:`ReactionConfig` (the
   constructor's own validation raises if anything is wrong).
2. The config round-trips through YAML.
3. Calling ``ASCICalculator.rank`` on a hand-crafted dataframe with all
   required columns produces a ranked output.
4. Citations are attached at the reaction level.
5. Each call returns a *fresh* instance (so callers can mutate without
   side-effects).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ascicat.calculator import ASCICalculator
from ascicat.reactions import get_default_config, list_reactions
from ascicat.spec import ReactionConfig

# All registered (reaction, pathway) pairs we want to exercise. Excludes
# the duplicate (HER, None) → (HER, 'acid') alias to avoid double-counting.
ALL_REACTIONS = [
    ("HER", "acid"),
    ("HER", "alkaline"),
    ("OER", "acid"),
    ("OER", "alkaline"),
    ("ORR", None),
    ("CO2RR", "CO"),
    ("CO2RR", "HCOOH"),
    ("CO2RR", "CH4"),
    ("CO2RR", "C2"),
    ("NRR", None),
]


def _synthetic_df_for(cfg: ReactionConfig, n: int = 5) -> pd.DataFrame:
    """Build a candidate dataframe whose columns match ``cfg.all_required_columns``.

    Values are chosen to be in-range for each scoring function so that
    every reaction produces non-NaN ASCI scores. We don't aim for
    physical realism here - just for "the calculator runs end-to-end".
    """
    rng = np.random.default_rng(seed=20260506)
    cols = cfg.all_required_columns()
    df = pd.DataFrame(index=range(n))

    for col in cols:
        # Heuristic value generation by column name
        c = col.lower()
        if "dg_h_minus_dg_n2h" in c:
            df[col] = rng.uniform(-0.2, 0.5, n)  # mostly passes guard
        elif "dg_pbx" in c:
            df[col] = rng.uniform(-0.3, 0.05, n)  # mostly stable
        elif "is_us_critical" in c or "is_critical" in c:
            df[col] = rng.integers(0, 2, n)  # 0 or 1
        elif "s_number" in c:
            df[col] = 10 ** rng.uniform(3.0, 7.0, n)
        elif "step_density" in c:
            df[col] = rng.uniform(0.0, 0.5, n)
        elif "abs_u_l" in c or "u_l" in c:
            df[col] = rng.uniform(0.0, 0.8, n)
        elif "eta_theo" in c:
            df[col] = rng.uniform(0.3, 0.9, n)
        elif "dg_o_minus_dg_oh" in c:
            df[col] = rng.uniform(1.0, 2.2, n)  # span the OER volcano
        elif c == "dg_h" or "dg_h" in c.split("_"):
            df[col] = rng.uniform(-0.3, 0.3, n)
        elif "dg_co" in c or "de_co" in c:
            df[col] = rng.uniform(-1.0, 1.0, n)
        elif "dg_cho" in c:
            df[col] = rng.uniform(-1.0, 0.0, n)
        elif "dg_ocho" in c:
            df[col] = rng.uniform(-0.8, 0.0, n)
        elif "dg_oh" in c:
            df[col] = rng.uniform(0.4, 1.2, n)
        elif "surface_energy" in c:
            df[col] = rng.uniform(0.5, 3.0, n)
        elif "cost_usd" in c or c == "cost":
            df[col] = 10 ** rng.uniform(0.0, 4.5, n)  # $1 - $30k
        elif "hhi" in c:
            df[col] = rng.uniform(500, 5000, n)
        elif "sigma" in c:
            df[col] = rng.uniform(0.05, 0.15, n)
        else:
            # generic fallback: small positive numbers in [0.1, 1.0]
            df[col] = rng.uniform(0.1, 1.0, n)

    return df


# ---------------------------------------------------------------------------
# Registry mechanics
# ---------------------------------------------------------------------------


def test_list_reactions_covers_all_pairs() -> None:
    pairs = set(list_reactions())
    expected = set(ALL_REACTIONS) | {
        ("HER", None),
        ("CO2RR", None),
    }
    # All expected pairs must be registered (others may be too).
    assert expected <= pairs


def test_unknown_reaction_raises() -> None:
    with pytest.raises(KeyError, match="unknown reaction"):
        get_default_config("FANTASY", pathway="X")


def test_case_insensitive_lookup() -> None:
    assert get_default_config("her").name == "HER"
    assert get_default_config("Co2RR", "CO").name == "CO2RR"


def test_default_pathway_falls_back() -> None:
    cfg = get_default_config("CO2RR")
    assert cfg.name == "CO2RR"
    # default for CO2RR is the CO pathway
    assert cfg.pathway == "CO"


def test_factory_returns_fresh_instance() -> None:
    a = get_default_config("HER", "acid")
    b = get_default_config("HER", "acid")
    # Frozen dataclasses with same fields ARE equal; we want fresh
    # instances so the user can replace() without affecting cache.
    assert a is not b


# ---------------------------------------------------------------------------
# Per-reaction validation, round-trip, end-to-end ranking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reaction,pathway", ALL_REACTIONS)
class TestPerReaction:
    def test_constructs(self, reaction: str, pathway: str | None) -> None:
        cfg = get_default_config(reaction, pathway)
        assert isinstance(cfg, ReactionConfig)
        assert cfg.name == reaction.upper()

    def test_has_three_pillars(
        self, reaction: str, pathway: str | None
    ) -> None:
        cfg = get_default_config(reaction, pathway)
        assert set(cfg.pillars.keys()) == {"activity", "stability", "cost"}

    def test_carries_top_level_citations(
        self, reaction: str, pathway: str | None
    ) -> None:
        cfg = get_default_config(reaction, pathway)
        assert len(cfg.references) >= 2, (
            f"{reaction}/{pathway}: expected ≥2 top-level citations"
        )

    def test_every_descriptor_has_references(
        self, reaction: str, pathway: str | None
    ) -> None:
        cfg = get_default_config(reaction, pathway)
        for pillar_name, pillar in cfg.pillars.items():
            for d in pillar.descriptors:
                assert len(d.references) >= 1, (
                    f"{reaction}/{pathway}.{pillar_name} "
                    f"descriptor {d.name!r}: missing reference"
                )

    def test_yaml_round_trip(
        self, reaction: str, pathway: str | None
    ) -> None:
        cfg = get_default_config(reaction, pathway)
        s = cfg.to_yaml()
        cfg2 = ReactionConfig.from_yaml(s)
        assert cfg2.to_dict() == cfg.to_dict()

    def test_calculator_runs_end_to_end(
        self, reaction: str, pathway: str | None
    ) -> None:
        cfg = get_default_config(reaction, pathway)
        df = _synthetic_df_for(cfg)
        out = ASCICalculator(cfg).rank(df)
        assert "ASCI_score" in out.columns
        assert "rank" in out.columns
        assert len(out) == len(df)
        # at least one finite score
        assert out["ASCI_score"].notna().any(), (
            f"{reaction}/{pathway}: all ASCI scores were NaN"
        )

    def test_pillar_scores_in_unit_interval(
        self, reaction: str, pathway: str | None
    ) -> None:
        cfg = get_default_config(reaction, pathway)
        df = _synthetic_df_for(cfg)
        out = ASCICalculator(cfg).rank(df)
        for col in ("S_activity", "S_stability", "S_cost", "ASCI_score"):
            finite = out[col].dropna()
            assert ((finite >= 0.0) & (finite <= 1.0)).all(), (
                f"{reaction}/{pathway}: {col} out of [0, 1]"
            )


# ---------------------------------------------------------------------------
# Specific reaction-defining checks
# ---------------------------------------------------------------------------


def test_her_acidic_has_zero_u_eq_and_zero_ph() -> None:
    cfg = get_default_config("HER", "acid")
    assert cfg.equilibrium_potential == 0.0
    assert cfg.operating_conditions["pH_op"] == 0.0


def test_her_alkaline_has_ph_14() -> None:
    cfg = get_default_config("HER", "alkaline")
    assert cfg.operating_conditions["pH_op"] == 14.0


def test_oer_acid_skews_weights_toward_stability() -> None:
    """Acidic OER is the iridium problem - stability should weigh more."""
    cfg = get_default_config("OER", "acid")
    w_a, w_s, w_c = cfg.default_weights
    assert w_s > w_a, "stability must outweigh activity for acidic OER"


def test_oer_acid_has_critical_minerals_guard() -> None:
    cfg = get_default_config("OER", "acid")
    guard_names = [g.name for g in cfg.cost.guards]
    assert any("critical" in g for g in guard_names)


def test_oer_acid_has_pourbaix_at_15v_ph0() -> None:
    cfg = get_default_config("OER", "acid")
    descriptor_names = [d.name for d in cfg.stability.descriptors]
    assert any("1.5V_pH0" in n for n in descriptor_names), (
        "acidic OER must have bulk-Pourbaix at the operating (1.5 V, pH 0)"
    )


def test_oer_acid_includes_s_number() -> None:
    cfg = get_default_config("OER", "acid")
    descriptor_names = [d.name for d in cfg.stability.descriptors]
    assert "S_number" in descriptor_names


def test_co2rr_co_apex_weaker_than_cu_optimum() -> None:
    # CO-product (Au/Ag) optimum is on the weak-binding side, ~-0.4 eV, and must
    # be LESS negative (weaker) than the Cu CH4/C2 optimum (~-0.6 eV), since
    # CO binding order is Au < Ag < Cu < Pt (more negative = stronger).
    co = get_default_config("CO2RR", "CO").activity.descriptors[0]
    assert co.scoring == "volcano_linear"
    assert co.params["x_star"] == pytest.approx(-0.4)
    cu_apex = get_default_config("CO2RR", "C2").activity.descriptors[0].params["x_star"]
    assert co.params["x_star"] > cu_apex  # CO product binds CO more weakly than Cu


def test_co2rr_ch4_has_two_activity_descriptors_geomean() -> None:
    cfg = get_default_config("CO2RR", "CH4")
    assert len(cfg.activity.descriptors) == 2
    assert cfg.activity.aggregator == "geometric_mean"


def test_nrr_has_her_suppression_guard() -> None:
    cfg = get_default_config("NRR")
    guard_cols = {g.name for g in cfg.activity.guards}
    assert "dG_H_minus_dG_N2H" in guard_cols


def test_nrr_skews_weights_toward_activity() -> None:
    """Activity is the dominant problem in NRR."""
    cfg = get_default_config("NRR")
    w_a, w_s, w_c = cfg.default_weights
    assert w_a >= 0.45
