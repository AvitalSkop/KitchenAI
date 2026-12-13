"""Units: parsing, normalisation and conversion to an ingredient's base unit.

Every quantity is converted into the ingredient's base unit (g / ml / pcs) before any
comparison. Cross-kind conversions use the ingredient's density (`g_per_ml`) or piece
weight (`g_per_piece`). When no conversion is possible the function returns None and the
verifier marks the item as "unverifiable" instead of guessing.
"""
from __future__ import annotations

import math
import re

from .knowledge_base import BLOCKED_COMPOUNDS, INGREDIENTS, STAPLES, Ingredient

# unit alias -> (kind, factor to the kind's base unit)
UNIT_ALIASES: dict[str, tuple[str, float]] = {}
for _names, _kind, _f in [
    (["g", "gr", "gram", "grams", "gramme", "grammes"], "mass", 1.0),
    (["kg", "kilo", "kilos", "kilogram", "kilograms"], "mass", 1000.0),
    (["lb", "lbs", "pound", "pounds"], "mass", 453.6),
    (["oz", "ounce", "ounces"], "mass", 28.35),
    (["ml", "milliliter", "milliliters", "millilitre", "millilitres"], "volume", 1.0),
    (["l", "liter", "liters", "litre", "litres"], "volume", 1000.0),
    (["cup", "cups"], "volume", 240.0),
    (["fl oz", "fluid ounce", "fluid ounces"], "volume", 29.5735),
    (["tbsp", "tablespoon", "tablespoons", "tbs"], "volume", 15.0),
    (["tsp", "teaspoon", "teaspoons"], "volume", 5.0),
    (["pcs", "pc", "piece", "pieces", "unit", "units", "whole", "x", "", "clove", "cloves",
      "slice", "slices", "fillet", "fillets", "head", "heads", "ball", "balls", "can", "cans", "tin", "tins",
      "stick", "sticks", "stalk", "stalks", "block", "blocks", "breast", "breasts", "thigh", "thighs",
      "steak", "steaks", "rasher", "rashers", "strip", "strips"], "count", 1.0),
    (["dozen"], "count", 12.0),
]:
    for _n in _names:
        UNIT_ALIASES[_n] = (_kind, _f)

BASE_KIND = {"g": "mass", "ml": "volume", "pcs": "count"}

# Units the model is allowed to use in the output (stated in the system prompt).
ALLOWED_OUTPUT_UNITS = ["g", "kg", "ml", "l", "pcs", "tsp", "tbsp", "cup"]


def normalize_unit(unit: str | None) -> tuple[str, float] | None:
    u = (unit or "").strip().lower().rstrip(".")
    return UNIT_ALIASES.get(u)


def to_base(ing: Ingredient, qty: float, unit: str | None) -> float | None:
    """Convert `qty unit` of ingredient `ing` into its base unit. None if impossible."""
    nu = normalize_unit(unit)
    if nu is None or qty is None:
        return None
    kind, factor = nu
    value = float(qty) * factor  # now in g / ml / pcs
    target = BASE_KIND[ing.unit]
    if kind == target:
        return value
    # convert value (in its own kind) to grams first. No density / piece weight => None
    # (never guess: an unconvertible amount is "unverifiable", which the verifier rejects).
    if kind == "mass":
        grams = value
    elif kind == "volume":
        grams = value * ing.g_per_ml if ing.g_per_ml else None
    else:  # count
        grams = value * ing.g_per_piece if ing.g_per_piece else None
    if grams is None:
        return None
    return from_grams(ing, grams)


def to_grams(ing: Ingredient, base_qty: float) -> float | None:
    """Amount in the ingredient's base unit -> grams (None if no conversion is known)."""
    if ing.unit == "g":
        return base_qty
    if ing.unit == "ml":
        return base_qty * ing.g_per_ml if ing.g_per_ml else None
    return base_qty * ing.g_per_piece if ing.g_per_piece else None


def from_grams(ing: Ingredient, grams: float) -> float | None:
    """Grams -> amount in the ingredient's base unit (None if no conversion is known)."""
    if ing.unit == "g":
        return grams
    if ing.unit == "ml":
        return grams / ing.g_per_ml if ing.g_per_ml else None
    return grams / ing.g_per_piece if ing.g_per_piece else None


def fmt_qty(x: float) -> str:
    """Human-friendly number formatting: 2 -> '2', 0.5 -> '0.5', 1.333 -> '1.33'."""
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.2f}".rstrip("0").rstrip(".")


def ceil_pcs(ing: Ingredient, x: float) -> float:
    """Pieces are indivisible for requirements: 1.2 eggs -> 2 eggs."""
    return float(math.ceil(x - 1e-9)) if ing.unit == "pcs" else round(x, 1)


# --------------------------------------------------------------------------------------
# Ingredient-name matching (used by the verifier on free-text model output)
# --------------------------------------------------------------------------------------
# Words that never change WHICH ingredient is meant. State words ("cooked", "dried", "frozen",
# "canned", "fresh", "whole") are deliberately NOT here: "cooked rice" != "rice".
_STOP = {"large", "small", "medium", "chopped", "diced", "sliced", "minced", "grated", "shredded", "ripe",
         "of", "some", "a", "an", "the", "organic", "peeled", "finely", "roughly", "for", "serving", "to",
         "taste", "optional", "pinch", "handful", "my", "about", "approx", "around", "halved",
         "softened", "melted", "beaten", "drained", "rinsed", "boneless", "skinless"}

def _norm(text: str) -> str:
    t = re.sub(r"\(.*?\)", " ", text.lower())
    t = re.sub(r"[^a-z\- ]", " ", t)
    return " ".join(w for w in t.split() if w not in _STOP)


def _build_alias_index() -> list[tuple[str, str | None]]:
    idx: dict[str, str | None] = {}
    for ing in INGREDIENTS.values():
        for a in ing.aliases + ing.generic:
            n = _norm(a)
            if n:
                assert idx.get(n, ing.name) == ing.name, f"alias {a!r} maps to two ingredients"
                idx[n] = ing.name
    for b in BLOCKED_COMPOUNDS:
        idx.setdefault(_norm(b), None)
    # longest first => "olive oil" beats "oil", "ice cream" beats "cream"
    return sorted(idx.items(), key=lambda t: -len(t[0]))


_ALIAS_INDEX = _build_alias_index()


def is_staple(name: str) -> bool:
    """Exact match against the closed STAPLES list (no suffix matching: "bell pepper" is NOT a staple)."""
    return _norm(name) in STAPLES


def match_ingredient(name: str) -> str | None:
    """Map a free-text ingredient name to a canonical lexicon name (or None).

    Compound names that are NOT the ingredient their head word suggests ("cream cheese",
    "chicken stock", "almond milk") are listed in BLOCKED_COMPOUNDS and map to None, so they
    count as unknown (= hallucinated) instead of silently matching cheddar / chicken / almonds."""
    n = _norm(name)
    if not n:
        return None
    padded = f" {n} "
    for alias, canon in _ALIAS_INDEX:
        if f" {alias} " in padded:
            return canon
    # crude singular/plural fallback
    for alias, canon in _ALIAS_INDEX:
        if f" {alias}s " in padded or (alias.endswith("s") and f" {alias[:-1]} " in padded):
            return canon
    return None
