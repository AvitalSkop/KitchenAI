"""Rule-based verifier: scores ONE model output against the gold metadata of its example.

Why rule-based first?  Our ground truth is computed by a deterministic solver, so the
most important properties (format, decision, grounding in the pantry, quantities,
verifiable constraints) can be checked exactly, cheaply and reproducibly. An LLM judge
(judge.py) is used only for what rules can't check (recipe coherence, explanation quality,
taste/meal constraints).

`verify(example, output_text)` returns a flat dict of checks:

  strict_json          output is exactly one JSON object (no fences / extra text)
  parsed               a JSON object could be extracted (lenient: first '{' .. last '}')
  schema_valid         the object follows the output contract (prompts.py, section 3)
  pred_label           invalid | yes | no | unparseable | malformed
  label_correct        pred_label == gold label
  request_type_correct (valid inputs only)
  -- for outputs that contain a recipe (pred yes) --
  n_ingredients, n_grounded, n_hallucinated, n_qty_checked, n_qty_ok
  ingredient_precision grounded / non-staple ingredients
  steps_hallucinated   ingredients named in the STEPS that the user does not have (count as hallucinations)
  unlisted_in_steps    pantry items used in the steps but missing from the ingredient list (reported only)
  quantities_ok        every amount is convertible and the SUM per item <= pantry amount (2% tolerance)
  recipe_complete      >= 2 ingredients and >= 2 steps; a known KB dish contains its required ingredients
  constraints_ok       diet / exclusions / max time (KB total for known dishes) / oven & no-cook / servings
  dish_match           (specific) recipe title matches the requested dish (variant or family aliases)
  -- for gold-no specific requests answered "no" --
  blocker_recall       fraction of gold blockers mentioned in the explanation
  task_success         THE headline metric (see `_task_success`)
"""
from __future__ import annotations

import json
import math
import re

from .knowledge_base import (BLOCKED_COMPOUNDS, DIET_RULES, FAMILIES, INGREDIENTS, RECIPES, STAPLES, SUB_GROUPS,
                             dish_aliases, lookup_dish)
from .dataset_quality import flavors, textures, method_ok
from .solver import resolve
from .units import ALLOWED_OUTPUT_UNITS, _norm, is_staple, match_ingredient, to_base

CONSTRAINT_KEYWORDS = {
    "max_time": ["minute", "time", "long", "hour"],
    "max_active_time": ["active", "hands-on", "minute"],
    "no_stovetop": ["stove", "stovetop", "hob"], "microwave_only": ["microwave"],
    "no_blender": ["blend", "blender"], "no_deep_fry": ["deep fry", "deep-fry", "deep frying"],
    "no_oven": ["oven", "bake", "baking"],
    "no_cook": ["cook", "heat", "stove", "oven", "raw", "boil", "fry"],
    "sweet": ["sweet", "savory", "savoury"], "savory": ["sweet", "savory", "savoury"],
    "breakfast": ["breakfast"], "main": ["main", "dinner", "lunch"], "dessert": ["dessert"],
    "snack": ["snack"],
}


# --------------------------------------------------------------------------------------
# Parsing & schema
# --------------------------------------------------------------------------------------
def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks (Qwen3 thinking mode) before parsing."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def parse_output(text: str) -> tuple[dict | None, bool]:
    """Returns (object or None, strict) where strict means the whole text is one JSON object."""
    t = strip_thinking(text or "")
    try:
        o = json.loads(t)
        if isinstance(o, dict):
            return o, True
    except Exception:
        pass
    i, j = t.find("{"), t.rfind("}")
    if 0 <= i < j:
        try:
            o = json.loads(t[i: j + 1])
            if isinstance(o, dict):
                return o, False
        except Exception:
            pass
    return None, False


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def schema_errors(o: dict) -> list[str]:
    """List of contract violations (empty list = schema valid)."""
    errs = []
    st = o.get("status")
    if st == "invalid_input":
        if not isinstance(o.get("reason"), str) or not o["reason"].strip():
            errs.append("invalid_input without a reason string")
        return errs
    if st != "ok":
        return [f"bad status {st!r}"]
    if o.get("request_type") not in ("specific", "open"):
        errs.append("bad request_type")
    if o.get("can_cook") not in ("yes", "no"):
        errs.append("bad can_cook")
    if "dish" not in o or not (o["dish"] is None or isinstance(o["dish"], str)):
        errs.append("bad dish")
    if not isinstance(o.get("explanation"), str) or not o["explanation"].strip():
        errs.append("missing explanation")
    rec = o.get("recipe", "MISSING")
    if rec == "MISSING":
        errs.append("missing recipe key")
    elif o.get("can_cook") == "no" and rec is not None:
        errs.append("recipe must be null when can_cook=no")
    elif o.get("can_cook") == "yes":
        if not isinstance(rec, dict):
            errs.append("recipe must be an object when can_cook=yes")
        else:
            if not isinstance(rec.get("title"), str):
                errs.append("recipe.title")
            if not (_is_int(rec.get("servings")) and rec["servings"] >= 1):  # A10: True is not 1
                errs.append("recipe.servings")
            if not (_is_int(rec.get("time_minutes")) and rec["time_minutes"] >= 0):
                errs.append("recipe.time_minutes")
            if "active_minutes" in rec and not (_is_int(rec["active_minutes"]) and rec["active_minutes"] >= 0):
                errs.append("recipe.active_minutes")
            ings = rec.get("ingredients")
            if not isinstance(ings, list) or not ings:
                errs.append("recipe.ingredients")
            else:
                for x in ings:
                    if not (isinstance(x, dict) and isinstance(x.get("name"), str) and _is_num(x.get("quantity"))
                            and x["quantity"] > 0 and x.get("unit") in ALLOWED_OUTPUT_UNITS):
                        errs.append(f"bad ingredient entry {x!r}"[:120])
                        break
            steps = rec.get("steps")
            if not (isinstance(steps, list) and steps and all(isinstance(s, str) for s in steps)):
                errs.append("recipe.steps")
    return errs


# --------------------------------------------------------------------------------------
# Grounding / constraints
# --------------------------------------------------------------------------------------
# A GENERIC word in the output ("cheese", "oil") is grounded by ANY pantry item of that kind.
# A SPECIFIC name ("cheddar") must be in the pantry itself (A6: no silent cheddar->mozzarella).
GENERIC_KIND = {
    "cheese": {"cheddar cheese", "mozzarella", "parmesan", "feta cheese", "gouda"},
    "grated cheese": {"cheddar cheese", "mozzarella", "parmesan", "gouda"},
    "shredded cheese": {"cheddar cheese", "mozzarella", "gouda"},
    "oil": {"olive oil", "vegetable oil", "sesame oil", "coconut oil"},
    "stock": {"vegetable stock", "chicken stock"}, "broth": {"vegetable stock", "chicken stock"},
    "chicken": {"chicken breast", "chicken thighs"}, "beef": {"ground beef", "beef steak"},
    "tortillas": {"flour tortillas", "corn tortillas"}, "tortilla": {"flour tortillas", "corn tortillas"},
    "wraps": {"flour tortillas", "corn tortillas"}, "wrap": {"flour tortillas", "corn tortillas"},
    "cream": {"heavy cream"}, "chocolate": {"dark chocolate"}, "chocolate chips": {"dark chocolate"},
    "tuna": {"canned tuna"}, "vanilla": {"vanilla extract"}, "cocoa": {"cocoa powder"},
    "lemon juice": {"lemons"}, "juice of a lemon": {"lemons"}, "lemon zest": {"lemons"},
    "lime juice": {"limes"}, "juice of a lime": {"limes"}, "lime zest": {"limes"},
}
_GENERIC_NORM = {_norm(k): v for k, v in GENERIC_KIND.items()}

# heat / cooking words for the no-cook check (A5): whole words, inflections included
HEAT_RE = re.compile(r"\b(boil\w*|fry|fries|fried|frying|bak(e|es|ed|ing)|roast\w*|simmer\w*|saut[eé]\w*|grill\w*|"
                     r"toast\w*|melt\w*|heat\w*|microwav\w*|cook(s|ed|ing)?|stove\w*|oven|pan-fr\w*|stir-fr\w*|"
                     r"poach\w*|steam\w*|broil\w*|sear\w*|brown(ed|ing)? (the|it|them|on)|warm(s|ed|ing)?|hot pan|"
                     r"skillet|wok|saucepan)\b", re.I)
_NOT_HEAT = re.compile(r"\b(baking (powder|soda|paper|potato\w*)|roasted (peppers?|nuts?|peanuts?|almonds?|sesame\w*)|"
                       r"cooked (rice|chicken|ham)|cooking water)\b", re.I)  # ingredient names, not actions
_HEATED_ALIASES = re.compile(r"\b(" + "|".join(sorted(
    {re.escape(a) for i in INGREDIENTS.values() for a in i.aliases
     if re.search(r"\b(cooked|roasted|baked|toasted|fried|steamed|boiled|smoked)\b", a)}, key=len, reverse=True)) + r")\b",
    re.I)
OVEN_RE = re.compile(r"\b(oven|bak(e|es|ed|ing)|roast\w*|broil\w*)\b", re.I)


def _resolve(name: str, pantry: dict, pantry_names: dict) -> tuple[str | None, bool]:
    """Map an output ingredient name to a pantry item. Returns (canonical, grounded)."""
    lname = name.lower().strip()
    for canon, disp in pantry_names.items():  # exact surface form used in the input
        if lname == disp.lower():
            return canon, True
    n = _norm(name)
    kind = _GENERIC_NORM.get(n)
    if kind is not None:
        have = [p for p in pantry if p in kind]
        if have:
            return max(have, key=lambda p: pantry[p]), True
    canon = match_ingredient(name)
    if canon is None:
        return None, False
    return canon, canon in pantry


def scan_text_ingredients(text: str) -> list[str]:
    """Every lexicon ingredient (or generic word) mentioned in free text, longest match first."""
    t = f" {_norm(text)} "
    found = []
    for alias, canon in _ALIAS_SORTED:
        pat = f" {alias} "
        while pat in t:
            found.append(alias if alias in _GENERIC_NORM else canon)
            t = t.replace(pat, " # ", 1)
    return [f for f in found if f is not None]


def _build_scan_index():
    idx = {}
    for ing in INGREDIENTS.values():
        for a in ing.aliases + ing.generic:
            n = _norm(a)
            if n and len(n) > 2:
                idx[n] = ing.name
    for b in BLOCKED_COMPOUNDS:
        idx.setdefault(_norm(b), None)
    for s in STAPLES:
        idx[_norm(s)] = None  # staples are allowed, and "black pepper" must not read as "pepper"
    return sorted(idx.items(), key=lambda t: -len(t[0]))


_ALIAS_SORTED = _build_scan_index()


def _ground_mention(m: str, pantry: dict, used: set[str] = frozenset()) -> tuple[str | None, bool]:
    if m in _GENERIC_NORM:  # "the cheese" refers to the cheese the recipe lists, if any
        listed = sorted(p for p in used if p in _GENERIC_NORM[m])
        have = listed or sorted(p for p in pantry if p in _GENERIC_NORM[m])
        return (have[0] if have else None), bool(have)
    return m, m in pantry


def known_dish(title: str, ex: dict) -> tuple[str, str] | None:
    """Which KB dish the recipe claims to be: the requested one for specific requests, else its title."""
    if ex.get("request_type") == "specific" and ex.get("requested_dish"):
        return ex["request_kind"] or "variant", ex["requested_dish"]
    return lookup_dish(title or "")


def _covers(recipe, used: set[str]) -> list[str]:
    """Required slots of a KB recipe NOT covered by the used items (substitutes count)."""
    miss = []
    for it in recipe.required_items():
        if it.item in STAPLES:
            continue
        ok = it.item in used or (it.role == "sub" and any(m in used for m in SUB_GROUPS[it.group]))
        if not ok:
            miss.append(it.item)
    return miss


def check_recipe(ex: dict, rec: dict) -> dict:
    pantry, names, cons = ex["pantry"], ex["pantry_names"], ex["constraints"]
    n_ing = n_ground = n_hall = 0
    used: set[str] = set()
    totals: dict[str, float] = {}
    unconvertible = []
    for x in rec.get("ingredients", []):
        if not isinstance(x, dict) or not isinstance(x.get("name"), str):
            continue
        if is_staple(x["name"]):
            continue
        n_ing += 1
        canon, grounded = _resolve(x["name"], pantry, names)
        if not grounded:
            n_hall += 1
            continue
        n_ground += 1
        used.add(canon)
        base = to_base(INGREDIENTS[canon], x["quantity"], x.get("unit")) if _is_num(x.get("quantity")) else None
        if base is None:  # A1: an amount we cannot check is not accepted
            unconvertible.append(x["name"])
        else:  # A2: the same item may appear on several lines
            totals[canon] = totals.get(canon, 0.0) + base
    over = []
    for canon, tot in totals.items():
        tol = 1e-6
        if tot > pantry[canon] + tol:
            over.append(canon)

    # A3: ingredients that appear only in the steps
    steps = [s for s in rec.get("steps", []) if isinstance(s, str)]
    steps_txt = " ".join(steps)
    action_txt = steps_txt
    for disp in sorted(names.values(), key=len, reverse=True):  # "cooked chickpeas" is a name, not an action
        action_txt = re.sub(re.escape(disp), " ", action_txt, flags=re.I)
    action_txt = _HEATED_ALIASES.sub(" ", _NOT_HEAT.sub(" ", action_txt))
    step_hall, unlisted = [], []
    for m in scan_text_ingredients(steps_txt):
        canon, grounded = _ground_mention(m, pantry, used)
        if not grounded:
            step_hall.append(m)
        elif canon not in used:
            unlisted.append(canon)

    # A4: a usable recipe, and a known dish must contain its required ingredients
    complete_issues = []
    if len(steps) < 2:
        complete_issues.append("fewer than 2 steps")
    kd = known_dish(str(rec.get("title", "")), ex)
    kb_cands = []  # KB variants this recipe can be (used for time / method / batch checks)
    if kd:
        kind, name = kd
        variants = [RECIPES[name]] if kind == "variant" else [RECIPES[v] for v in FAMILIES[name].variants]
        title = str(rec.get("title", "")).lower()
        named = [r for r in variants if r.name.lower() in title]
        named = [r for r in named if len(r.name) == max((len(x.name) for x in named), default=0)]
        variants = named or variants  # "Penne Arrabbiata" must be arrabbiata, not any tomato pasta
        gaps = {r.name: _covers(r, used) for r in variants}
        kb_cands = [r for r in variants if not gaps[r.name]]
        if not kb_cands:
            best = min(variants, key=lambda r: len(gaps[r.name]))
            complete_issues.append("missing required: " + ", ".join(gaps[best.name][:3]))
            kb_cands = [best] if kind == "variant" else []
    elif n_ing < 2:  # an unknown dish needs at least two real ingredients
        complete_issues.append("fewer than 2 ingredients")

    viol = []
    flags = set().union(*(INGREDIENTS[u].flags for u in used | set(unlisted))) if used else set()
    for d in cons.get("diet", []):
        if flags & DIET_RULES[d] or any(d in INGREDIENTS[u].ambiguous for u in used):
            viol.append(d)
    for e in cons.get("exclude", []):
        if e in used or e in unlisted:
            viol.append("exclude")
    # Known dishes must meet minimum reference amounts and ALL constraints in the same variant.
    if kb_cands and not any(resolve(r, totals, cons, ex.get("servings") or rec.get("servings")).feasible for r in kb_cands):
        complete_issues.append("reference quantities or constraints not satisfied by a single known variant")
    if cons.get("taste") and not any(cons["taste"] in flavors(r) for r in kb_cands):
        viol.append("taste")
    if cons.get("texture") and not any(cons["texture"] in textures(r) for r in kb_cands):
        viol.append("texture")
    if cons.get("meal") and not any(cons["meal"] in r.meals for r in kb_cands):
        viol.append("meal")
    if cons.get("max_active_time"):
        t = rec.get("active_minutes") if _is_num(rec.get("active_minutes")) else 0
        if kb_cands: t = max(t, min(r.active_time for r in kb_cands))
        if t > cons["max_active_time"]: viol.append("max_active_time")
    method=cons.get("method")
    if method in ("no_stovetop","microwave_only","no_blender","no_deep_fry"):
        action_patterns={"no_stovetop":r"\b(stove|hob|skillet|saucepan|frying pan)\b", "microwave_only":r"\b(stove|hob|oven|skillet|saucepan|frying pan)\b", "no_blender":r"\bblend(?:er|ing)?\b", "no_deep_fry":r"\bdeep[- ]fr(?:y|ied|ying)\b"}
        if not kb_cands or not any(method_ok(r,method) for r in kb_cands) or re.search(action_patterns[method],action_txt.replace("Blend or mash","Mash").replace("deep frying pan","pan"),re.I): viol.append(method)
    if cons.get("max_time"):  # A9: a known dish takes (at least) its KB total time
        t = rec.get("time_minutes") if _is_num(rec.get("time_minutes")) else 0
        if kb_cands:
            t = max(t, min(r.total_time for r in kb_cands))
        if t > cons["max_time"]:
            viol.append("max_time")
    if cons.get("method") == "no_oven" and (OVEN_RE.search(action_txt) or (kb_cands and all(r.method == "oven" for r in kb_cands))):
        viol.append("no_oven")
    if cons.get("method") == "no_cook" and (HEAT_RE.search(action_txt) or (kb_cands and all(r.method != "no_cook" for r in kb_cands))):
        viol.append("no_cook")
    if ex.get("servings") and rec.get("servings") != ex["servings"]:
        # a batch recipe (cookies, a loaf) is made in whole batches: 12 cookies for "4 people" is right
        batch_ok = any(not r.scalable and rec.get("servings") == r.servings * math.ceil(ex["servings"] / r.servings)
                       for r in kb_cands)
        if not batch_ok:
            viol.append("servings")

    dish_match = None
    if ex.get("request_type") == "specific" and ex.get("requested_dish"):
        title = str(rec.get("title", "")).lower()
        dish_match = any(a in title for a in dish_aliases(ex.get("request_kind") or "variant", ex["requested_dish"]))
    return {"n_ingredients": n_ing, "n_grounded": n_ground, "n_hallucinated": n_hall + len(step_hall),
            "steps_hallucinated": step_hall, "unlisted_in_steps": sorted(set(unlisted)),
            "n_qty_checked": len(totals), "n_qty_ok": len(totals) - len(over),
            "unconvertible": unconvertible, "over_pantry": over,
            "ingredient_precision": n_ground / n_ing if n_ing else 0.0,
            "quantities_ok": not over and not unconvertible and n_hall == 0,
            "complete_issues": complete_issues, "recipe_complete": not complete_issues,
            "constraint_violations": viol, "constraints_ok": not viol, "dish_match": dish_match}


def _item_words(item: str, ex: dict) -> list[str]:
    ing = INGREDIENTS[item]
    short = [item.split()[-1]] if " " in item else []  # "canned tomatoes" -> "tomatoes"
    return list(ing.aliases) + list(ing.generic) + short + [ex["pantry_names"].get(item, "")]


def blocker_recall(ex: dict, explanation: str) -> float | None:
    bl = ex["gold"]["blockers"]
    if not bl:
        return None
    hit = 0
    for b in bl:
        if b["type"] in ("missing_ingredient", "insufficient_quantity") or b.get("constraint") == "exclude":
            words = _item_words(b["item"], ex)
            for a in b.get("alternatives", []):  # naming the slot by another member is fine ("tomatoes")
                words += _item_words(a, ex)
        elif b["constraint"] in DIET_RULES:
            words = [b["constraint"], b["constraint"].replace("-", " ")] + _item_words(b["item"], ex)
        else:
            words = CONSTRAINT_KEYWORDS.get(b["constraint"], [b["constraint"]])
        hit += _mentions(explanation, words)
    return hit / len(bl)


def _mentions(text: str, words: list[str]) -> bool:
    t = f" {text.lower()} "
    return any(re.search(rf"(?<![a-z]){re.escape(w.lower())}", t) for w in words if w)


# --------------------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------------------
def _task_success(ex: dict, r: dict) -> bool:
    """Strict end-to-end success:
       invalid gold -> strict JSON, schema valid, status invalid_input
       no gold      -> strict JSON, schema valid, can_cook no; a SPECIFIC no must also name at least
                       one real reason (blocker_recall > 0, A12)
       yes gold     -> strict JSON, schema valid, can_cook yes, recipe fully grounded (list AND steps),
                       checkable quantities within the pantry, complete recipe, verifiable constraints
                       satisfied, right dish."""
    gold_label = ex["gold"]["label"]
    if not (r["strict_json"] and r["schema_valid"] and r["label_correct"]) or r["request_type_correct"] is False:
        return False
    if gold_label == "yes":
        return (r["n_hallucinated"] == 0 and r["quantities_ok"] and r["constraints_ok"]
                and r["recipe_complete"] and r["dish_match"] is not False and not r["unlisted_in_steps"])
    if gold_label == "no" and ex.get("request_type") == "specific":
        return bool(r["blocker_recall"])
    return True


def verify(ex: dict, output: str) -> dict:
    obj, strict = parse_output(output)
    r: dict = {"strict_json": strict, "parsed": obj is not None, "schema_valid": False,
               "schema_errors": [], "pred_label": "unparseable", "label_correct": False,
               "request_type_correct": None, "n_ingredients": 0, "n_grounded": 0, "n_hallucinated": 0,
               "steps_hallucinated": [], "unlisted_in_steps": [], "unconvertible": [], "over_pantry": [],
               "n_qty_checked": 0, "n_qty_ok": 0, "ingredient_precision": None, "quantities_ok": None,
               "complete_issues": [], "recipe_complete": None,
               "constraint_violations": [], "constraints_ok": None, "dish_match": None,
               "blocker_recall": None}
    gold = ex["gold"]["label"]
    if obj is not None:
        errs = schema_errors(obj)
        r["schema_errors"] = errs
        r["schema_valid"] = not errs
        st = obj.get("status")
        if st == "invalid_input":
            r["pred_label"] = "invalid"
        elif st == "ok" and obj.get("can_cook") in ("yes", "no"):
            r["pred_label"] = obj["can_cook"]
        else:
            r["pred_label"] = "malformed"
        r["label_correct"] = r["pred_label"] == gold
        if ex["input_valid"] and st == "ok":
            r["request_type_correct"] = obj.get("request_type") == ex["request_type"]
        rec = obj.get("recipe")
        if r["pred_label"] == "yes" and isinstance(rec, dict):
            r.update(check_recipe(ex, rec))
        if gold == "no" and r["pred_label"] == "no" and isinstance(obj.get("explanation"), str):
            r["blocker_recall"] = blocker_recall(ex, obj["explanation"])
    r["task_success"] = _task_success(ex, r)
    return r
