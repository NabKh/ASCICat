"""Built-in reaction default-config registry.

::

    from ascicat.reactions import get_default_config, list_reactions

    cfg = get_default_config("OER", pathway="acid")
    cfg = get_default_config("CO2RR", pathway="CO")
    cfg = get_default_config("HER")              # acid by default

Each entry is a factory function returning a freshly-constructed
:class:`~ascicat.spec.ReactionConfig`. We construct fresh on each call
because configs are immutable; the user can then mutate via
:meth:`~ascicat.spec.ReactionConfig.with_weights` or
:func:`~dataclasses.replace` without affecting subsequent callers.

Inventory
---------
+-------------+-------------+--------------------------------+
| reaction    | pathway     | description                    |
+=============+=============+================================+
| HER         | acid        | acidic HER (default)           |
+-------------+-------------+--------------------------------+
| HER         | alkaline    | alkaline HER                   |
+-------------+-------------+--------------------------------+
| OER         | acid        | acidic OER (iridium problem)   |
+-------------+-------------+--------------------------------+
| OER         | alkaline    | alkaline OER (NiFe-(OOH))      |
+-------------+-------------+--------------------------------+
| ORR         | (none)      | PEMFC cathode                  |
+-------------+-------------+--------------------------------+
| CO2RR       | CO          | 2e⁻ reduction to CO            |
+-------------+-------------+--------------------------------+
| CO2RR       | HCOOH       | 2e⁻ reduction to formate       |
+-------------+-------------+--------------------------------+
| CO2RR       | CH4         | 8e⁻ reduction to CH₄ / CH₃OH   |
+-------------+-------------+--------------------------------+
| CO2RR       | C2          | 12e⁻ reduction to C₂ products  |
+-------------+-------------+--------------------------------+
| NRR         | (none)      | electrochemical NH₃ synthesis  |
+-------------+-------------+--------------------------------+

10 entries (HER ships with both acid + alkaline variants).
"""

from __future__ import annotations

from collections.abc import Callable

from ascicat.reactions import (
    co2rr_c2,
    co2rr_ch4,
    co2rr_co,
    co2rr_hcooh,
    her,
    nrr,
    oer_acid,
    oer_alkaline,
    orr,
)
from ascicat.spec import ReactionConfig

_FactoryT = Callable[[], ReactionConfig]


def _her_acid() -> ReactionConfig:
    return her.default_config(alkaline=False)


def _her_alkaline() -> ReactionConfig:
    return her.default_config(alkaline=True)


_REGISTRY: dict[tuple[str, str | None], _FactoryT] = {
    # HER
    ("HER", None): _her_acid,        # default → acid
    ("HER", "acid"): _her_acid,
    ("HER", "alkaline"): _her_alkaline,
    # OER
    ("OER", "acid"): oer_acid.default_config,
    ("OER", "alkaline"): oer_alkaline.default_config,
    # ORR
    ("ORR", None): orr.default_config,
    # CO2RR pathways
    ("CO2RR", "CO"): co2rr_co.default_config,
    ("CO2RR", "HCOOH"): co2rr_hcooh.default_config,
    ("CO2RR", "CH4"): co2rr_ch4.default_config,
    ("CO2RR", "C2"): co2rr_c2.default_config,
    ("CO2RR", None): co2rr_co.default_config,  # default pathway → CO
    # NRR
    ("NRR", None): nrr.default_config,
}


def get_default_config(
    reaction: str, pathway: str | None = None
) -> ReactionConfig:
    """Look up a built-in default reaction config.

    Parameters
    ----------
    reaction : str
        ``'HER'``, ``'OER'``, ``'ORR'``, ``'CO2RR'``, or ``'NRR'``.
        Case-insensitive.
    pathway : str | None, optional
        Reaction-specific pathway identifier. ``None`` selects the
        canonical default for the reaction. See class docstring for
        the inventory.

    Returns
    -------
    ReactionConfig
        A freshly-constructed (immutable) config; safe to mutate via
        ``with_weights`` / ``replace`` without affecting other callers.

    Raises
    ------
    KeyError
        If the ``(reaction, pathway)`` pair is not registered.
    """
    key = (reaction.upper(), pathway)
    if key in _REGISTRY:
        return _REGISTRY[key]()

    # Fallback: try the reaction's "default" entry
    fallback = (reaction.upper(), None)
    if fallback in _REGISTRY:
        return _REGISTRY[fallback]()

    available = sorted(_REGISTRY.keys(), key=lambda kv: (kv[0], kv[1] or ""))
    raise KeyError(
        f"unknown reaction/pathway {key}; registered: {available}"
    )


def list_reactions() -> list[tuple[str, str | None]]:
    """Return all registered (reaction, pathway) pairs, sorted."""
    # Sort by (reaction, pathway-or-empty-string) so None pathways collate
    # before non-None ones - pure-None comparisons would TypeError.
    return sorted(_REGISTRY.keys(), key=lambda kv: (kv[0], kv[1] or ""))


__all__ = ["get_default_config", "list_reactions"]
