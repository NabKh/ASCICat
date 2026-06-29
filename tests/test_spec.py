"""Unit tests for ``ascicat.spec`` - DescriptorSpec, PillarSpec, ReactionConfig.

Focus areas:
- Constructor validation (every error path).
- Default-weight derivation and weight-sum tolerance.
- Immutability (frozen dataclass + MappingProxyType).
- Round-trip serialization (dict, JSON, YAML).
- Required-column extraction.
- Convenience accessors (``activity``, ``stability``, ``cost``,
  ``with_weights``, ``descriptor_columns``).
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
import yaml

from ascicat.spec import (
    PILLAR_NAMES,
    VALID_DIRECTIONS,
    DescriptorSpec,
    PillarSpec,
    ReactionConfig,
)

# ---------------------------------------------------------------------------
# Helpers - minimal valid building blocks
# ---------------------------------------------------------------------------


def _her_activity_descriptor() -> DescriptorSpec:
    return DescriptorSpec(
        name="dG_H",
        units="eV",
        scoring="volcano_linear",
        params={"x_star": 0.0, "sigma": 0.15},
        direction="volcano",
        description="Gibbs free energy of H adsorption (CHE-corrected)",
        references=("10.1149/1.1856988",),
    )


def _surface_energy_descriptor() -> DescriptorSpec:
    return DescriptorSpec(
        name="surface_energy",
        units="J/m^2",
        scoring="inverse_linear",
        params={"x_min": 0.5, "x_max": 2.5},
        direction="lower_better",
    )


def _cost_descriptor() -> DescriptorSpec:
    return DescriptorSpec(
        name="cost_USD_per_kg",
        units="USD/kg",
        scoring="lower_is_better_log",
        params={"x_min": 0.5, "x_max": 100_000.0},
        direction="lower_better",
    )


def _her_config() -> ReactionConfig:
    return ReactionConfig(
        name="HER",
        pathway=None,
        equilibrium_potential=0.0,
        operating_conditions={"U_op_V_RHE": 0.0, "pH_op": 0.0, "T_K": 298.15},
        pillars={
            "activity": PillarSpec(
                name="activity", descriptors=(_her_activity_descriptor(),)
            ),
            "stability": PillarSpec(
                name="stability", descriptors=(_surface_energy_descriptor(),)
            ),
            "cost": PillarSpec(
                name="cost", descriptors=(_cost_descriptor(),)
            ),
        },
        default_weights=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        description="HER acidic - ΔG_H volcano + γ + $/kg",
        references=("10.1038/nmat1752",),
    )


# ---------------------------------------------------------------------------
# DescriptorSpec
# ---------------------------------------------------------------------------


class TestDescriptorSpec:
    def test_valid_construction(self) -> None:
        d = _her_activity_descriptor()
        assert d.name == "dG_H"
        assert d.scoring == "volcano_linear"
        assert d.params["x_star"] == 0.0
        assert d.references == ("10.1149/1.1856988",)

    def test_empty_name_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            DescriptorSpec(name="", units="eV", scoring="volcano_linear")

    def test_unknown_scoring_rejected(self) -> None:
        with pytest.raises(ValueError, match="not in ScoringRegistry"):
            DescriptorSpec(name="x", units="eV", scoring="not_a_scorer")

    def test_invalid_direction_rejected(self) -> None:
        with pytest.raises(ValueError, match="must be one of"):
            DescriptorSpec(
                name="x", units="eV", scoring="volcano_linear", direction="sideways"
            )

    def test_valid_directions_accepted(self) -> None:
        for d in VALID_DIRECTIONS:
            DescriptorSpec(
                name="x", units="eV", scoring="volcano_linear", direction=d
            )

    def test_params_immutable(self) -> None:
        d = _her_activity_descriptor()
        with pytest.raises(TypeError):
            d.params["x_star"] = 999.0  # type: ignore[index]

    def test_dataclass_frozen(self) -> None:
        d = _her_activity_descriptor()
        with pytest.raises(FrozenInstanceError):
            d.name = "other"  # type: ignore[misc]

    def test_references_tuple(self) -> None:
        # list input becomes tuple
        d = DescriptorSpec(
            name="x",
            units="eV",
            scoring="volcano_linear",
            references=["10.1/aaa", "10.1/bbb"],  # type: ignore[arg-type]
        )
        assert d.references == ("10.1/aaa", "10.1/bbb")
        assert isinstance(d.references, tuple)

    def test_uncertainty_column_optional(self) -> None:
        d = DescriptorSpec(
            name="dG_H",
            units="eV",
            scoring="volcano_linear",
            uncertainty_column="dG_H_sigma",
        )
        assert d.uncertainty_column == "dG_H_sigma"

    def test_to_dict_from_dict_round_trip(self) -> None:
        d = _her_activity_descriptor()
        d2 = DescriptorSpec.from_dict(d.to_dict())
        assert d2 == d

    def test_from_dict_missing_required_field(self) -> None:
        with pytest.raises(KeyError, match="requires"):
            DescriptorSpec.from_dict({"name": "x"})

    def test_from_dict_with_only_required(self) -> None:
        d = DescriptorSpec.from_dict({"name": "x", "scoring": "volcano_linear"})
        assert d.units == ""
        assert d.direction == "volcano"


# ---------------------------------------------------------------------------
# PillarSpec
# ---------------------------------------------------------------------------


class TestPillarSpec:
    def test_valid_single_descriptor(self) -> None:
        p = PillarSpec(name="activity", descriptors=(_her_activity_descriptor(),))
        assert p.aggregator == "weighted_sum"
        assert p.aggregator_weights == (1.0,)

    def test_default_weights_equal(self) -> None:
        p = PillarSpec(
            name="activity",
            descriptors=(_her_activity_descriptor(), _surface_energy_descriptor()),
        )
        assert p.aggregator_weights == (0.5, 0.5)

    def test_invalid_pillar_name(self) -> None:
        with pytest.raises(ValueError, match="must be one of"):
            PillarSpec(
                name="performance",  # not in PILLAR_NAMES
                descriptors=(_her_activity_descriptor(),),
            )

    def test_empty_descriptors_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            PillarSpec(name="activity", descriptors=())

    def test_unknown_aggregator_rejected(self) -> None:
        with pytest.raises(ValueError, match="not in PillarAggregator"):
            PillarSpec(
                name="activity",
                descriptors=(_her_activity_descriptor(),),
                aggregator="random_pick",
            )

    def test_weights_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="entries but descriptors"):
            PillarSpec(
                name="activity",
                descriptors=(_her_activity_descriptor(),),
                aggregator_weights=(0.5, 0.5),
            )

    def test_weights_negative_rejected(self) -> None:
        with pytest.raises(ValueError, match="≥ 0"):
            PillarSpec(
                name="activity",
                descriptors=(_her_activity_descriptor(), _surface_energy_descriptor()),
                aggregator_weights=(1.5, -0.5),
            )

    def test_weights_dont_sum_to_one_rejected(self) -> None:
        with pytest.raises(ValueError, match="sum to 1"):
            PillarSpec(
                name="activity",
                descriptors=(_her_activity_descriptor(), _surface_energy_descriptor()),
                aggregator_weights=(0.3, 0.3),
            )

    def test_weights_one_third_round_off_accepted(self) -> None:
        # 1/3 + 1/3 + 1/3 has small float error - must still validate
        p = PillarSpec(
            name="activity",
            descriptors=(
                DescriptorSpec(name="a", units="eV", scoring="volcano_linear"),
                DescriptorSpec(name="b", units="eV", scoring="volcano_linear"),
                DescriptorSpec(name="c", units="eV", scoring="volcano_linear"),
            ),
            aggregator_weights=(1 / 3, 1 / 3, 1 / 3),
        )
        assert p.aggregator_weights is not None
        assert sum(p.aggregator_weights) == pytest.approx(1.0)

    def test_descriptors_immutable_tuple(self) -> None:
        p = PillarSpec(name="activity", descriptors=[_her_activity_descriptor()])
        # list input becomes tuple
        assert isinstance(p.descriptors, tuple)

    def test_descriptors_must_be_descriptorspec(self) -> None:
        with pytest.raises(TypeError, match="DescriptorSpec"):
            PillarSpec(name="activity", descriptors=("not_a_spec",))  # type: ignore[arg-type]

    def test_guards_must_be_descriptorspec(self) -> None:
        with pytest.raises(TypeError, match="DescriptorSpec"):
            PillarSpec(
                name="stability",
                descriptors=(_surface_energy_descriptor(),),
                guards=("not_a_spec",),  # type: ignore[arg-type]
            )

    def test_descriptor_columns(self) -> None:
        p = PillarSpec(
            name="activity",
            descriptors=(_her_activity_descriptor(), _surface_energy_descriptor()),
        )
        assert p.descriptor_columns() == ("dG_H", "surface_energy")

    def test_required_columns_excludes_uncertainty(self) -> None:
        # Uncertainty σ-columns are NOT required at calculator runtime -
        # only the SensitivityAnalyzer (M7) reads them.
        d = DescriptorSpec(
            name="dG_H",
            units="eV",
            scoring="volcano_linear",
            uncertainty_column="dG_H_sigma",
        )
        p = PillarSpec(name="activity", descriptors=(d,))
        assert p.required_columns() == ("dG_H",)
        assert p.uncertainty_columns() == ("dG_H_sigma",)

    def test_required_columns_includes_guards(self) -> None:
        guard = DescriptorSpec(
            name="dG_pbx_at_0V_pH0",
            units="eV/atom",
            scoring="binary_guard",
            params={"predicate": "<=", "threshold": 0.0},
        )
        p = PillarSpec(
            name="stability",
            descriptors=(_surface_energy_descriptor(),),
            guards=(guard,),
        )
        assert "dG_pbx_at_0V_pH0" in p.required_columns()

    def test_to_dict_from_dict_round_trip(self) -> None:
        guard = DescriptorSpec(
            name="dG_pbx",
            units="eV/atom",
            scoring="binary_guard",
            params={"predicate": "<=", "threshold": 0.0},
        )
        p = PillarSpec(
            name="stability",
            descriptors=(_surface_energy_descriptor(),),
            aggregator="geometric_mean",
            aggregator_weights=(1.0,),
            guards=(guard,),
        )
        p2 = PillarSpec.from_dict(p.to_dict())
        assert p2 == p


# ---------------------------------------------------------------------------
# ReactionConfig
# ---------------------------------------------------------------------------


class TestReactionConfig:
    def test_valid_construction(self) -> None:
        cfg = _her_config()
        assert cfg.name == "HER"
        assert cfg.equilibrium_potential == 0.0
        assert cfg.default_weights == (1 / 3, 1 / 3, 1 / 3)

    def test_empty_name_rejected(self) -> None:
        cfg_dict = _her_config().to_dict()
        cfg_dict["name"] = ""
        with pytest.raises(ValueError, match="non-empty"):
            ReactionConfig.from_dict(cfg_dict)

    def test_pillars_must_have_three_keys(self) -> None:
        with pytest.raises(ValueError, match="must have exactly keys"):
            ReactionConfig(
                name="HER",
                pathway=None,
                equilibrium_potential=0.0,
                operating_conditions={},
                pillars={
                    "activity": PillarSpec(
                        name="activity",
                        descriptors=(_her_activity_descriptor(),),
                    ),
                },  # missing stability + cost
            )

    def test_pillar_key_must_match_pillar_name(self) -> None:
        bad = PillarSpec(name="cost", descriptors=(_cost_descriptor(),))
        with pytest.raises(ValueError, match="\\.name must be"):
            ReactionConfig(
                name="HER",
                pathway=None,
                equilibrium_potential=0.0,
                operating_conditions={},
                pillars={
                    "activity": bad,  # name='cost' but key='activity' - mismatch
                    "stability": PillarSpec(
                        name="stability", descriptors=(_surface_energy_descriptor(),)
                    ),
                    "cost": PillarSpec(
                        name="cost", descriptors=(_cost_descriptor(),)
                    ),
                },
            )

    def test_default_weights_negative_rejected(self) -> None:
        with pytest.raises(ValueError, match="≥ 0"):
            ReactionConfig(
                name="HER",
                pathway=None,
                equilibrium_potential=0.0,
                operating_conditions={},
                pillars={
                    "activity": PillarSpec(
                        name="activity",
                        descriptors=(_her_activity_descriptor(),),
                    ),
                    "stability": PillarSpec(
                        name="stability", descriptors=(_surface_energy_descriptor(),)
                    ),
                    "cost": PillarSpec(
                        name="cost", descriptors=(_cost_descriptor(),)
                    ),
                },
                default_weights=(1.5, 0.0, -0.5),
            )

    def test_default_weights_dont_sum_to_one_rejected(self) -> None:
        with pytest.raises(ValueError, match="sum to 1"):
            ReactionConfig(
                name="HER",
                pathway=None,
                equilibrium_potential=0.0,
                operating_conditions={},
                pillars={
                    "activity": PillarSpec(
                        name="activity",
                        descriptors=(_her_activity_descriptor(),),
                    ),
                    "stability": PillarSpec(
                        name="stability", descriptors=(_surface_energy_descriptor(),)
                    ),
                    "cost": PillarSpec(
                        name="cost", descriptors=(_cost_descriptor(),)
                    ),
                },
                default_weights=(0.4, 0.4, 0.4),
            )

    def test_operating_conditions_non_numeric_rejected(self) -> None:
        with pytest.raises(ValueError, match="numeric"):
            ReactionConfig(
                name="HER",
                pathway=None,
                equilibrium_potential=0.0,
                operating_conditions={"pH_op": "low"},  # non-numeric
                pillars={
                    "activity": PillarSpec(
                        name="activity", descriptors=(_her_activity_descriptor(),)
                    ),
                    "stability": PillarSpec(
                        name="stability", descriptors=(_surface_energy_descriptor(),)
                    ),
                    "cost": PillarSpec(
                        name="cost", descriptors=(_cost_descriptor(),)
                    ),
                },
            )

    def test_pillars_key_order_canonicalised(self) -> None:
        # construct with a "cost-first" dict
        cfg = ReactionConfig(
            name="HER",
            pathway=None,
            equilibrium_potential=0.0,
            operating_conditions={},
            pillars={
                "cost": PillarSpec(
                    name="cost", descriptors=(_cost_descriptor(),)
                ),
                "stability": PillarSpec(
                    name="stability", descriptors=(_surface_energy_descriptor(),)
                ),
                "activity": PillarSpec(
                    name="activity", descriptors=(_her_activity_descriptor(),)
                ),
            },
        )
        # iteration is canonical order regardless of input order
        assert tuple(cfg.pillars.keys()) == PILLAR_NAMES

    def test_convenience_accessors(self) -> None:
        cfg = _her_config()
        assert cfg.activity.name == "activity"
        assert cfg.stability.name == "stability"
        assert cfg.cost.name == "cost"

    def test_all_required_columns(self) -> None:
        cfg = _her_config()
        cols = cfg.all_required_columns()
        assert "dG_H" in cols
        assert "surface_energy" in cols
        assert "cost_USD_per_kg" in cols
        # sorted, deduplicated
        assert list(cols) == sorted(set(cols))

    def test_with_weights(self) -> None:
        cfg = _her_config()
        cfg2 = cfg.with_weights(0.5, 0.3, 0.2)
        assert cfg2.default_weights == (0.5, 0.3, 0.2)
        # original unchanged
        assert cfg.default_weights == (1 / 3, 1 / 3, 1 / 3)

    def test_with_weights_invalid_sum(self) -> None:
        cfg = _her_config()
        with pytest.raises(ValueError, match="sum to 1"):
            cfg.with_weights(0.5, 0.3, 0.5)

    def test_to_dict_from_dict_round_trip(self) -> None:
        cfg = _her_config()
        cfg2 = ReactionConfig.from_dict(cfg.to_dict())
        # equality on frozen dataclasses compares all fields
        assert cfg2.name == cfg.name
        assert cfg2.equilibrium_potential == cfg.equilibrium_potential
        assert cfg2.default_weights == cfg.default_weights
        assert cfg2.activity == cfg.activity
        assert cfg2.stability == cfg.stability
        assert cfg2.cost == cfg.cost

    def test_to_json_from_json_round_trip(self) -> None:
        cfg = _her_config()
        s = cfg.to_json()
        cfg2 = ReactionConfig.from_json(s)
        assert cfg2.to_dict() == cfg.to_dict()

    def test_to_yaml_from_yaml_round_trip(self) -> None:
        cfg = _her_config()
        s = cfg.to_yaml()
        cfg2 = ReactionConfig.from_yaml(s)
        assert cfg2.to_dict() == cfg.to_dict()

    def test_yaml_is_human_readable(self) -> None:
        cfg = _her_config()
        s = cfg.to_yaml()
        # block format, not flow style
        assert "name: HER" in s
        assert "activity:" in s
        # references are preserved
        assert "10.1149/1.1856988" in s

    def test_yaml_preserves_immutability(self) -> None:
        # serialise → load via yaml.safe_load → from_dict gives a frozen instance
        cfg = _her_config()
        s = cfg.to_yaml()
        loaded = yaml.safe_load(s)
        assert isinstance(loaded, dict)
        cfg2 = ReactionConfig.from_dict(loaded)
        with pytest.raises(FrozenInstanceError):
            cfg2.name = "other"  # type: ignore[misc]

    def test_pillars_immutable(self) -> None:
        cfg = _her_config()
        with pytest.raises(TypeError):
            cfg.pillars["activity"] = None  # type: ignore[index]
        with pytest.raises(TypeError):
            cfg.operating_conditions["pH_op"] = 7.0  # type: ignore[index]
