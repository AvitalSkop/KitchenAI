"""Deterministic feasibility solver = the source of ground-truth labels.

    resolve(recipe, pantry, constraints, servings)   -> Plan for ONE recipe variant
    resolve_family(family, ...)                       -> best Plan among a family's variants
    feasible_recipes(pantry, constraints, servings)  -> all KB variants that CAN be made
    choose_open_dish(...)                            -> deterministic best dish for an open request

A recipe is feasible iff
  1. every REQUIRED item ("req") is in the pantry in sufficient quantity and allowed by the
     user's hard constraints,
  2. every SUBSTITUTABLE item ("sub") is covered by itself or by a member of its substitution
     group that the user has in sufficient quantity and that is allowed,
  3. the recipe satisfies the recipe-level constraints (max total time, no oven / no cooking,
     taste and meal type).
OPTIONAL items ("opt") are used when available and allowed, otherwise left out; they never
block a dish. One pantry item is never counted twice: quantities are allocated item by item.

Inputs
------
pantry       dict canonical_ingredient -> amount in base unit
constraints  dict with optional keys:
               diet: list[str]      (keys of DIET_RULES; includes diets from the user profile)
               exclude: list[str]   (canonical ingredients the user cannot / will not eat: hard)
               max_time: int        (minutes, compared with the TOTAL time incl. waiting)
               method: str          ("no_oven" | "no_cook")
               taste: str           ("sweet" | "savory")
               meal: str            (one of MEALS)
               dislikes: list[str]  (SOFT: avoided when possible, never makes a dish infeasible)
               likes: list[str]     (SOFT: preferred when choosing a dish for an open request)
servings     int or None (None = the recipe's default servings)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .knowledge_base import DIET_RULES, FAMILIES, INGREDIENTS, RECIPES, SUB_GROUPS, Recipe, RecipeItem
from .units import from_grams, to_grams
from .dataset_quality import flavors, textures, method_ok

EPS = 1e-6


@dataclass
class Plan:
    recipe: str
    servings: int
    feasible: bool
    blockers: list[dict] = field(default_factory=list)
    used: list[dict] = field(default_factory=list)      # {"slot", "item", "qty", "role", "substituted"}
    dropped: list[dict] = field(default_factory=list)   # optional items left out: {"item", "reason"}
    pref_conflicts: list[str] = field(default_factory=list)  # disliked items that are still used

    @property
    def used_items(self) -> set[str]:
        return {u["item"] for u in self.used}

    @property
    def substitutions(self) -> list[tuple[str, str]]:
        return [(u["slot"], u["item"]) for u in self.used if u["substituted"]]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def scale_info(recipe: Recipe, servings: int | None) -> tuple[float, int]:
    """(factor, servings actually produced). Batch recipes are made in whole batches."""
    if not servings:
        return 1.0, recipe.servings
    if recipe.scalable:
        return servings / recipe.servings, servings
    k = max(1, math.ceil(servings / recipe.servings - EPS))
    return float(k), k * recipe.servings


def round_need(item: str, q: float) -> float:
    """Pieces are indivisible (1.2 eggs -> 2 eggs); other units are rounded to 0.1."""
    return float(math.ceil(q - 1e-9)) if INGREDIENTS[item].unit == "pcs" else round(q, 1)


def convert_qty(ref: str, member: str, qty_ref: float, group: str) -> float | None:
    """Amount of `member` that replaces `qty_ref` (base unit of `ref`) in substitution `group`."""
    ratios = SUB_GROUPS[group]
    if ref == member:
        return qty_ref
    ri, mi = INGREDIENTS[ref], INGREDIENTS[member]
    factor = ratios[member] / ratios[ref]
    if ri.unit == mi.unit and not (ri.unit == "pcs" and ri.g_per_piece and mi.g_per_piece):
        return qty_ref * factor
    g = to_grams(ri, qty_ref)
    if g is None:
        return None
    return from_grams(mi, g * factor)


def violation(item: str, constraints: dict) -> str | None:
    """The first hard constraint that `item` violates (diet name or 'exclude'), else None."""
    flags = INGREDIENTS[item].flags
    for d in constraints.get("diet", []) or []:
        if flags & DIET_RULES[d] or d in INGREDIENTS[item].ambiguous:
            return d
    if item in (constraints.get("exclude") or []):
        return "exclude"
    return None


def recipe_level_blockers(recipe: Recipe, constraints: dict) -> list[dict]:
    out = []
    if constraints.get("max_time") and recipe.total_time > constraints["max_time"]:
        out.append({"type": "constraint_conflict", "constraint": "max_time", "item": recipe.total_time})
    method = constraints.get("method")
    if method == "no_oven" and recipe.method == "oven":
        out.append({"type": "constraint_conflict", "constraint": "no_oven", "item": "oven"})
    if method == "no_cook" and recipe.method != "no_cook":
        out.append({"type": "constraint_conflict", "constraint": "no_cook", "item": recipe.method})
    if constraints.get("taste") and constraints["taste"] not in flavors(recipe):
        out.append({"type": "constraint_conflict", "constraint": constraints["taste"], "item": recipe.taste})
    if method and method not in ("no_oven", "no_cook") and not method_ok(recipe, method):
        out.append({"type":"constraint_conflict", "constraint":method, "item":recipe.method})
    if constraints.get("texture") and constraints["texture"] not in textures(recipe):
        out.append({"type":"constraint_conflict", "constraint":constraints["texture"], "item":"texture"})
    if constraints.get("max_active_time") and recipe.active_time > constraints["max_active_time"]:
        out.append({"type":"constraint_conflict", "constraint":"max_active_time", "item":recipe.active_time})
    if constraints.get("meal") and constraints["meal"] not in recipe.meals:
        out.append({"type": "constraint_conflict", "constraint": constraints["meal"], "item": "meal type"})
    return out


# --------------------------------------------------------------------------------------
# core
# --------------------------------------------------------------------------------------
def resolve(recipe: Recipe | str, pantry: dict[str, float], constraints: dict | None = None,
            servings: int | None = None) -> Plan:
    if isinstance(recipe, str):
        recipe = RECIPES[recipe]
    constraints = constraints or {}
    dislikes = set(constraints.get("dislikes") or [])
    factor, out_srv = scale_info(recipe, servings)
    remaining = dict(pantry)
    plan = Plan(recipe.name, out_srv, False)

    def take(item, q):
        remaining[item] = remaining.get(item, 0.0) - q

    order = ([it for it in recipe.items if it.role == "req"] + [it for it in recipe.items if it.role == "sub"] +
             [it for it in recipe.items if it.role == "opt"])
    for it in order:
        need = round_need(it.item, it.qty * factor)
        if it.role == "req":
            v = violation(it.item, constraints)
            if v:
                plan.blockers.append({"type": "constraint_conflict", "constraint": v, "item": it.item})
                continue
            have = remaining.get(it.item, 0.0)
            if have <= EPS:
                plan.blockers.append({"type": "missing_ingredient", "item": it.item, "need": need, "have": 0.0})
            elif have + EPS < need:
                plan.blockers.append({"type": "insufficient_quantity", "item": it.item, "need": need, "have": have})
            else:
                take(it.item, need)
                plan.used.append({"slot": it.item, "item": it.item, "qty": need, "role": "req", "substituted": False})
                if it.item in dislikes:
                    plan.pref_conflicts.append(it.item)
        elif it.role == "sub":
            _resolve_sub(it, factor, remaining, constraints, dislikes, plan, take)
        else:  # optional
            v = violation(it.item, constraints)
            have = remaining.get(it.item, 0.0)
            if v:
                plan.dropped.append({"item": it.item, "reason": v})
            elif it.item in dislikes:
                plan.dropped.append({"item": it.item, "reason": "dislike"})
            elif have <= EPS:
                plan.dropped.append({"item": it.item, "reason": "missing"})
            elif have + EPS < need:
                plan.dropped.append({"item": it.item, "reason": "insufficient"})
            else:
                take(it.item, need)
                plan.used.append({"slot": it.item, "item": it.item, "qty": need, "role": "opt", "substituted": False})
    plan.blockers += recipe_level_blockers(recipe, constraints)
    plan.feasible = not plan.blockers
    return plan


def _resolve_sub(it: RecipeItem, factor, remaining, constraints, dislikes, plan: Plan, take):
    ref = it.item
    members = list(SUB_GROUPS[it.group])
    cands = [ref] + [m for m in members if m != ref]
    allowed = [c for c in cands if not violation(c, constraints)]
    if not allowed:
        plan.blockers.append({"type": "constraint_conflict", "constraint": violation(ref, constraints), "item": ref})
        return
    # prefer: not disliked, then the reference item, then group order
    allowed.sort(key=lambda c: (c in dislikes, cands.index(c)))
    needs = {}
    for c in allowed:
        q = convert_qty(ref, c, it.qty * factor, it.group)
        if q is not None:
            needs[c] = round_need(c, q)
    for c in allowed:
        if c in needs and remaining.get(c, 0.0) + EPS >= needs[c] and remaining.get(c, 0.0) > EPS:
            take(c, needs[c])
            plan.used.append({"slot": ref, "item": c, "qty": needs[c], "role": "sub", "substituted": c != ref})
            if c in dislikes:
                plan.pref_conflicts.append(c)
            return
    present = [c for c in allowed if c in needs and remaining.get(c, 0.0) > EPS]
    alts = [c for c in allowed if c != ref]
    if present:
        best = max(present, key=lambda c: remaining[c] / needs[c])
        plan.blockers.append({"type": "insufficient_quantity", "item": best, "need": needs[best],
                              "have": remaining[best], "slot": ref, "alternatives": alts})
    else:
        need_ref = needs.get(ref, round_need(ref, it.qty * factor))
        # if the reference item itself is forbidden, report the slot as missing an allowed option
        plan.blockers.append({"type": "missing_ingredient", "item": ref, "need": need_ref, "have": 0.0,
                              "slot": ref, "alternatives": alts,
                              **({"forbidden": violation(ref, constraints)} if violation(ref, constraints) else {})})


def plan_score(p: Plan, likes: set[str], meal_given: bool = False) -> tuple:
    """Higher is better: no disliked items, more liked items, a real meal (unless the user named the
    meal type: a dip or a side is a poor answer to "what can I cook?"), fewer substitutions, more
    optional items used, more pantry items used; name as the final deterministic tie-break."""
    used = p.used_items
    r = RECIPES[p.recipe]
    proper = meal_given or bool({"main", "breakfast", "dessert"} & set(r.meals))
    return (-len(p.pref_conflicts), len(used & likes), proper, -len(p.substitutions),
            sum(u["role"] == "opt" for u in p.used), len(used))


def resolve_family(family: str, pantry, constraints=None, servings=None) -> Plan:
    """Best feasible variant of a family; if none is feasible, the 'closest' variant
    (fewest blockers, then KB order) so the explanation can name what is missing."""
    constraints = constraints or {}
    likes = set(constraints.get("likes") or [])
    plans = [resolve(v, pantry, constraints, servings) for v in FAMILIES[family].variants]
    ok = [p for p in plans if p.feasible]
    if ok:
        return max(ok, key=lambda p: (plan_score(p, likes), [-ord(ch) for ch in p.recipe]))
    return min(plans, key=lambda p: (len(p.blockers), plans.index(p)))


def resolve_request(kind: str, name: str, pantry, constraints=None, servings=None) -> Plan:
    return resolve(name, pantry, constraints, servings) if kind == "variant" else \
        resolve_family(name, pantry, constraints, servings)


def feasible_recipes(pantry: dict[str, float], constraints: dict | None, servings: int | None) -> list[str]:
    return [r.name for r in RECIPES.values() if resolve(r, pantry, constraints, servings).feasible]


def choose_open_dish(pantry, constraints=None, servings=None) -> tuple[Plan | None, list[Plan]]:
    """For an OPEN request: (best plan, all feasible plans sorted best-first)."""
    constraints = constraints or {}
    likes = set(constraints.get("likes") or [])
    plans = [resolve(r, pantry, constraints, servings) for r in RECIPES.values()]
    mg = bool(constraints.get("meal"))
    ok = sorted([p for p in plans if p.feasible], key=lambda p: (plan_score(p, likes, mg), p.recipe), reverse=True)
    return (ok[0] if ok else None), ok


# ---- backwards-compatible API (used by older scripts / tests) ----
def required_amounts(recipe: Recipe, servings: int | None) -> dict[str, float]:
    factor, _ = scale_info(recipe, servings)
    return {it.item: round_need(it.item, it.qty * factor) for it in recipe.items}


def blockers(recipe: Recipe, pantry, constraints, servings) -> list[dict]:
    return resolve(recipe, pantry, constraints, servings).blockers
