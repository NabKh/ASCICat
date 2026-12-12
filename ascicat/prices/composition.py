"""Composition parsing and composition-level price, supply-risk and criticality.

A catalyst is usually not a single element. This module turns a composition
string into element amounts and aggregates the per-element data bundled with
ASCICat (prices, production shares, critical-mineral flags) to the material.

Rules (stated here because they change rankings and must be reported):

- **Price** (USD per kg of material) is the *mass-fraction*-weighted mean of
  the element prices, ``p = sum_i w_i p_i`` with ``w_i = x_i M_i / sum_j x_j M_j``
  (``x`` atom amounts, ``M`` standard atomic weights). A price per kilogram
  must be weighted by mass; weighting by atomic fraction under-weights heavy
  elements such as Ir, Pt, Sn and Sb.
- Elements in ``zero_cost_elements`` (default H, N, O) carry mass but no price,
  so an oxide is priced per kilogram of oxide from its metal content.
- **HHI** of a material is, by default, the highest HHI among its priced
  constituents (``rule="max"``: supply risk is set by the most concentrated
  input). ``rule="mass_weighted"`` gives the mass-fraction-weighted mean.
- **Critical-mineral flag** is 1 if any constituent is on the list.
- A constituent missing from a table makes the result NaN (never a silent 0),
  except that one critical constituent is enough to flag the material.

Accepted composition strings: ordinary formulas (``Cu3Pt``, ``Fe2Sb4``,
``Co(BiO3)2``, ``Na2Se2O7``, fractional ``Pt0.5Au0.5``) and the
``Element-fraction`` notation of the Open Catalyst datasets
(``Pt-0.5-Au-0.5``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Literal

# Standard atomic weights (IUPAC, abridged to five significant figures where
# an interval is given). Covers every element in the bundled tables plus the
# common non-metals of catalyst formulas.
ATOMIC_WEIGHTS: dict[str, float] = {
    "H": 1.008, "Li": 6.94, "Be": 9.0122, "B": 10.81, "C": 12.011, "N": 14.007,
    "O": 15.999, "F": 18.998, "Na": 22.990, "Mg": 24.305, "Al": 26.982,
    "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45, "K": 39.098,
    "Ca": 40.078, "Sc": 44.956, "Ti": 47.867, "V": 50.942, "Cr": 51.996,
    "Mn": 54.938, "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546,
    "Zn": 65.38, "Ga": 69.723, "Ge": 72.630, "As": 74.922, "Se": 78.971,
    "Br": 79.904, "Rb": 85.468, "Sr": 87.62, "Y": 88.906, "Zr": 91.224,
    "Nb": 92.906, "Mo": 95.95, "Ru": 101.07, "Rh": 102.91, "Pd": 106.42,
    "Ag": 107.87, "Cd": 112.41, "In": 114.82, "Sn": 118.71, "Sb": 121.76,
    "Te": 127.60, "I": 126.90, "Cs": 132.91, "Ba": 137.33, "La": 138.91,
    "Ce": 140.12, "Pr": 140.91, "Nd": 144.24, "Sm": 150.36, "Eu": 151.96,
    "Gd": 157.25, "Tb": 158.93, "Dy": 162.50, "Ho": 164.93, "Er": 167.26,
    "Tm": 168.93, "Yb": 173.05, "Lu": 174.97, "Hf": 178.49, "Ta": 180.95,
    "W": 183.84, "Re": 186.21, "Os": 190.23, "Ir": 192.22, "Pt": 195.08,
    "Au": 196.97, "Hg": 200.59, "Tl": 204.38, "Pb": 207.2, "Bi": 208.98,
}

DEFAULT_ZERO_COST_ELEMENTS: frozenset[str] = frozenset({"H", "N", "O"})

_TOKEN = re.compile(r"([A-Z][a-z]?)|(\d*\.?\d+)|(\()|(\))")
_OC_NOTATION = re.compile(r"^[A-Z][a-z]?-\d*\.?\d+(-[A-Z][a-z]?-\d*\.?\d+)*$")


def parse_composition(formula: str) -> dict[str, float]:
    """Return ``{element: amount}`` for a composition string.

    Raises
    ------
    ValueError
        If the string cannot be parsed or names an unknown element symbol.
    """
    if not isinstance(formula, str) or not formula.strip():
        raise ValueError(f"composition must be a non-empty string, got {formula!r}")
    s = formula.strip().replace(" ", "")

    if _OC_NOTATION.match(s):
        parts = s.split("-")
        out: dict[str, float] = {}
        for el, amt in zip(parts[0::2], parts[1::2], strict=True):
            _check_symbol(el, formula)
            out[el] = out.get(el, 0.0) + float(amt)
        return out

    pos = 0
    stack: list[dict[str, float]] = [{}]
    last: dict[str, float] | str | None = None  # element symbol or closed group
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if m is None:
            raise ValueError(f"cannot parse composition {formula!r} at {s[pos:]!r}")
        el, num, opn, cls = m.groups()
        pos = m.end()
        if el:
            _check_symbol(el, formula)
            stack[-1][el] = stack[-1].get(el, 0.0) + 1.0
            last = el
        elif num:
            n = float(num)
            if isinstance(last, str):
                stack[-1][last] += n - 1.0
            elif isinstance(last, dict):
                for k, v in last.items():
                    stack[-1][k] += v * (n - 1.0)
            else:
                raise ValueError(f"number without element in {formula!r}")
            last = None
        elif opn:
            stack.append({})
            last = None
        elif cls:
            if len(stack) == 1:
                raise ValueError(f"unbalanced parentheses in {formula!r}")
            group = stack.pop()
            for k, v in group.items():
                stack[-1][k] = stack[-1].get(k, 0.0) + v
            last = group
    if len(stack) != 1:
        raise ValueError(f"unbalanced parentheses in {formula!r}")
    comp = {k: v for k, v in stack[0].items() if v > 0}
    if not comp:
        raise ValueError(f"empty composition {formula!r}")
    return comp


def _check_symbol(el: str, formula: str) -> None:
    if el not in ATOMIC_WEIGHTS:
        raise ValueError(f"unknown element symbol {el!r} in {formula!r}")


def mass_fractions(composition: dict[str, float]) -> dict[str, float]:
    """Mass fraction of each element from atom amounts."""
    masses = {el: n * ATOMIC_WEIGHTS[el] for el, n in composition.items()}
    total = sum(masses.values())
    return {el: m / total for el, m in masses.items()}


def atomic_fractions(composition: dict[str, float]) -> dict[str, float]:
    """Atom fraction of each element."""
    total = sum(composition.values())
    return {el: n / total for el, n in composition.items()}


def composition_price(
    formula: str,
    prices: dict[str, float],
    *,
    basis: Literal["mass", "atomic"] = "mass",
    zero_cost_elements: Iterable[str] = DEFAULT_ZERO_COST_ELEMENTS,
) -> float:
    """Price in USD per kg of material.

    ``basis="mass"`` (default) is the physically correct weighting for a
    price quoted per kilogram. ``basis="atomic"`` is provided only to
    reproduce earlier analyses that weighted by atom fraction.
    Returns NaN if a priced constituent is missing from ``prices``.
    """
    if basis not in {"mass", "atomic"}:
        raise ValueError(f"basis must be 'mass' or 'atomic', got {basis!r}")
    comp = parse_composition(formula)
    free = set(zero_cost_elements)
    frac = mass_fractions(comp) if basis == "mass" else atomic_fractions(comp)
    total = 0.0
    for el, f in frac.items():
        if el in free:
            continue
        if el not in prices:
            return math.nan
        total += f * float(prices[el])
    return total


def composition_hhi(
    formula: str,
    element_hhi: dict[str, float],
    *,
    rule: Literal["max", "mass_weighted"] = "max",
    zero_cost_elements: Iterable[str] = DEFAULT_ZERO_COST_ELEMENTS,
) -> float:
    """Supply-concentration index (0-10,000) of a material.

    ``rule="max"`` (default): the highest HHI among constituents other than
    ``zero_cost_elements``. ``rule="mass_weighted"``: their mass-fraction-weighted
    mean, renormalised over those constituents. NaN if a constituent has no HHI.
    """
    if rule not in {"max", "mass_weighted"}:
        raise ValueError(f"rule must be 'max' or 'mass_weighted', got {rule!r}")
    comp = parse_composition(formula)
    free = set(zero_cost_elements)
    wf = {el: f for el, f in mass_fractions(comp).items() if el not in free}
    if not wf:
        return math.nan
    vals = {}
    for el in wf:
        h = element_hhi.get(el, math.nan)
        if h is None or (isinstance(h, float) and math.isnan(h)):
            return math.nan
        vals[el] = float(h)
    if rule == "max":
        return max(vals.values())
    norm = sum(wf.values())
    return sum(wf[el] * vals[el] for el in wf) / norm


def composition_critical(
    formula: str,
    flags: dict[str, bool],
    *,
    zero_cost_elements: Iterable[str] = DEFAULT_ZERO_COST_ELEMENTS,
) -> float:
    """1.0 if any constituent is flagged critical, 0.0 if all are known and
    none is, NaN if none is flagged but at least one is missing from ``flags``.
    """
    comp = parse_composition(formula)
    free = set(zero_cost_elements)
    unknown = False
    for el in comp:
        if el in free:
            continue
        if el not in flags:
            unknown = True
            continue
        if flags[el]:
            return 1.0
    return math.nan if unknown else 0.0
