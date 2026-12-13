"""Synthetic dataset generation (v2, after the data review).

For every example we generate
  * an INPUT text (valid or invalid),
  * structured gold METADATA (pantry, constraints, profile, gold label, blockers, plan ...),
  * one GOLD output (the correct JSON answer: SFT target / DPO "chosen"),
  * several NEGATIVE outputs tagged with an `error_type` (DPO "rejected" + verifier meta-eval),
  * a `group_id` and a `split`: paraphrases and counterfactual profile pairs share a group and
    therefore always land in the same split (no train/test leakage between near-duplicates).

Labels are never hand-written: the numeric surface quantities are converted at rendering time
and the solver computes the label. The free-text meaning itself is not independently parsed here. Samples whose label does not match the intended category,
or whose label would depend on an AMBIGUOUS fact (see Ingredient.ambiguous), are rejected and
re-drawn. A NO label is only produced from a provable reason: a missing / insufficient REQUIRED
ingredient with no allowed substitute, a hard constraint, or (open requests) a pantry whose every
substantial ingredient is forbidden.

Valid categories (gold label)
  specific_yes              yes  (variant or family request; may use substitutes / skip optional items)
  specific_no_missing       no   (a substantial required ingredient is absent, no substitute)
  specific_no_insufficient  no   (... present but not enough; ~45% are near the boundary)
  specific_no_constraint    no   (diet / allergy / exclusion / total time / equipment)
  open_yes                  yes
  open_no                   no   (every substantial item violates a diet / allergy, or needs cooking
                                  when no cooking is possible)
Invalid categories: see INVALID_CATEGORIES (label "invalid").
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import Counter

from . import phrasing as P
from .knowledge_base import (DIET_RULES, FAMILIES, INGREDIENTS, NON_FOOD_ITEMS, NON_FOOD_REQUESTS, RECIPES,
                             SUB_GROUPS, Ingredient, Recipe, dish_aliases)
from .solver import Plan, choose_open_dish, resolve, resolve_request, scale_info
from .units import fmt_qty, to_base
from . import dataset_quality as Q

LABEL_SHARES = {"yes": 0.60, "no": 0.28, "invalid": 0.12}
YES_CATEGORIES = {"specific_yes": 0.55, "open_yes": 0.45}
NO_CATEGORIES = {"specific_no_missing": 0.28, "specific_no_insufficient": 0.28, "specific_no_constraint": 0.26,
                 "open_no": 0.18}
VALID_CATEGORIES = list(YES_CATEGORIES) + list(NO_CATEGORIES)
INVALID_CATEGORIES = ["off_topic", "no_ingredients", "missing_quantities", "unrealistic_quantity",
                      "non_food_items", "non_food_request", "non_english", "gibberish"]
P_PARAPHRASE = 0.12        # share of groups that get a second, differently phrased input
P_PROFILE = 0.22           # share of valid inputs with a user profile
P_COUNTERFACTUAL = 0.30    # share of valid groups that TRY to get a profile-only counterfactual twin

# Words the user would naturally write for an ingredient that is sold by the piece/can.
COUNT_WORD = {"canned chickpeas": "can", "black beans": "can", "kidney beans": "can", "white beans": "can",
              "canned tomatoes": "can", "coconut milk": "can", "canned tuna": "can", "mozzarella": "ball",
              "tofu": "block", "butter": "stick", "broccoli": "head", "cauliflower": "head", "cabbage": "head"}
PIECE_NOUN = {"chicken breast": ("chicken breast", "chicken breasts"), "chicken thighs": ("chicken thigh", "chicken thighs"),
              "salmon": ("salmon fillet", "salmon fillets"), "white fish fillets": ("cod fillet", "cod fillets"),
              "beef steak": ("steak", "steaks"), "bacon": ("slice of bacon", "slices of bacon"),
              "ham": ("slice of ham", "slices of ham"), "dates": ("date", "dates")}


# ======================================================================================
# names and amounts
# ======================================================================================
def display_name(ing: Ingredient, qty: float, rng: random.Random) -> str:
    """A natural surface form (never a match-only generic alias such as 'cheese' or 'stock')."""
    cands = [a for a in ing.aliases if a not in ing.generic]
    if ing.unit == "pcs":
        sing = [a for a in cands if not a.endswith("s")]
        plur = [a for a in cands if a.endswith("s")] or cands
        if qty == 1 and sing:
            return rng.choice(sing) if rng.random() < 0.3 else min(sing, key=len)
        return rng.choice(plur) if rng.random() < 0.3 else (ing.name if ing.name in plur else plur[0])
    return rng.choice(cands) if rng.random() < 0.35 else ing.name


def _round_to(x: float, step: float) -> float:
    return max(step, round(x / step) * step)


def render_amount(ing: Ingredient, base: float, rng: random.Random) -> tuple[str, str, float, str | None]:
    """Choose how to write `base` (base units). Returns (qty_text, unit, parsed_base, noun_override)."""
    if ing.unit == "pcs":
        q = max(1, int(round(base)))
        return str(q), "", float(q), None
    opts: list[tuple[str, float, str | None]] = []
    step = 10 if base >= 100 else 5 if base >= 20 else 1
    if ing.unit == "g":
        opts.append(("g", _round_to(base, step), None))
        if base >= 500:
            opts.append(("kg", _round_to(base / 1000, 0.1), None))
        if rng.random() < 0.15 and base >= 25:
            opts.append(("oz", _round_to(base / 28.35, 1), None) if base < 400 else ("lb", _round_to(base / 453.6, 0.25), None))
        if ing.g_per_ml and 40 <= base <= 6 * 240 * ing.g_per_ml and rng.random() < 0.3:
            opts.append(("cups", _round_to(base / ing.g_per_ml / 240, 0.25), None))
        if ing.g_per_ml and base / ing.g_per_ml <= 60 and ing.seasoning:
            opts.append(("tbsp", _round_to(base / ing.g_per_ml / 15, 1), None))
    else:  # ml
        opts.append(("ml", _round_to(base, step), None))
        if base >= 500:
            opts.append(("l", _round_to(base / 1000, 0.1), None))
        if 60 <= base <= 1500:
            opts.append(("cups", _round_to(base / 240, 0.25), None))
        if base < 90:
            opts.append(("tbsp", _round_to(base / 15, 1), None))
    if ing.g_per_piece and ing.name in COUNT_WORD | PIECE_NOUN:
        n = base / ing.g_per_piece if ing.unit == "g" else base * (ing.g_per_ml or 1) / ing.g_per_piece
        if 0.8 <= n <= 12 and abs(n - round(n)) < 0.25:
            opts += [("count", float(max(1, round(n))), None)] * 2
    unit, q, _ = rng.choice(opts)
    if unit == "count":
        k = int(q)
        if ing.name in COUNT_WORD:
            w = COUNT_WORD[ing.name]
            return str(k), w + ("s" if k > 1 else ""), float(to_base(ing, k, w)), None
        sing, plur = PIECE_NOUN[ing.name]
        return str(k), "", float(to_base(ing, k, "pcs")), (sing if k == 1 else plur)
    parsed = to_base(ing, q, unit)
    if q == 1 and unit == "cups":
        unit = "cup"
    return fmt_qty(q), unit, float(parsed), None


def fmt_item(q: str, unit: str, name: str, pk: P.Picker) -> str:
    if unit == "":
        return pk.pick("item_count", P.ITEM_COUNT).format(q=q, n=name)
    t = pk.pick("item_unit", P.ITEM_UNIT)
    if unit not in ("g", "kg", "ml", "l", "oz", "lb") and "{q}{u}" in t:
        t = t.replace("{q}{u}", "{q} {u}")
    if unit in ("can", "cans", "ball", "balls", "block", "blocks", "stick", "sticks", "head", "heads") and "of" not in t:
        t = "{q} {u} of {n}"
    return t.format(q=q, u=unit, n=name)


def render_pantry(items: list[str], pk: P.Picker, rng: random.Random) -> str:
    style = rng.choice(P.LIST_STYLE)
    if style == "sentence":
        body = ", ".join(items[:-1]) + (" and " if len(items) > 1 else "") + items[-1]
        return pk.pick("pantry_sentence", P.PANTRY_SENTENCE) + body + "."
    if style == "comma":
        return pk.pick("pantry_header", P.PANTRY_HEADER) + " " + ", ".join(items) + "."
    if style == "dash":
        return pk.pick("pantry_header", P.PANTRY_HEADER) + "\n" + "\n".join(f"- {i}" for i in items)
    if style == "bullet":
        return pk.pick("pantry_header", P.PANTRY_HEADER) + "\n" + "\n".join(f"* {i}" for i in items)
    if style == "numbered":
        return "\n".join(f"{k + 1}. {i}" for k, i in enumerate(items))
    return "; ".join(items)


def exclusion_name(item: str) -> str:
    return item


# ======================================================================================
# constraints, profile, request text
# ======================================================================================
def render_constraints(c: dict, pk: P.Picker) -> list[str]:
    out = [pk.pick(f"diet_{d}", P.DIET[d]) for d in c.get("diet_text", [])]
    if c.get("taste"):
        out.append(pk.pick(f"taste_{c['taste']}", P.TASTE[c["taste"]]))
    if c.get("texture"):
        out.append(pk.pick(f"texture_{c['texture']}", P.TEXTURE[c["texture"]]))
    if c.get("max_active_time"):
        out.append(pk.pick("active_time", P.ACTIVE_TIME).format(t=c["max_active_time"]))
    if c.get("meal"):
        out.append(pk.pick(f"meal_{c['meal']}", P.MEAL[c["meal"]]))
    if c.get("max_time"):
        out.append(pk.pick("time", P.TIME).format(t=c["max_time"]))
    if c.get("method"):
        out.append(pk.pick(f"method_{c['method']}", P.METHOD[c["method"]]))
    for x in c.get("exclude_text", []):
        nm = exclusion_name(x)
        out.append(pk.pick("exclude", P.EXCLUDE).format(x=nm, X=P.cap(nm)))
    return out


def render_profile(profile: dict, pk: P.Picker, rng: random.Random) -> str:
    diet, allergies = profile.get("diet"), profile.get("allergies", [])
    likes, dislikes = profile.get("likes", []), profile.get("dislikes", [])
    al_words = [P.ALLERGEN_WORD.get(a, exclusion_name(a)) for a in allergies]
    if rng.random() < 0.5:  # labeled
        parts = []
        if diet:
            parts.append(diet)
        if al_words:
            parts.append("allergic to " + " and ".join(al_words))
        if likes:
            parts.append("likes " + ", ".join(exclusion_name(x) for x in likes))
        if dislikes:
            parts.append("dislikes " + ", ".join(exclusion_name(x) for x in dislikes))
        return pk.pick("profile_labeled", P.PROFILE_LABELED).format(body="; ".join(parts) + ".")
    parts = []
    if diet:
        parts.append(pk.pick("profile_diet", P.NATURAL_DIET).format(diet=diet))
    if al_words:
        a = " and ".join(al_words)
        parts.append(pk.pick("profile_allergy", P.NATURAL_ALLERGY).format(a=a, A=P.cap(a)))
    if likes:
        l_ = " and ".join(exclusion_name(x) for x in likes)
        parts.append(pk.pick("profile_like", P.NATURAL_LIKE).format(l=l_, L=P.cap(l_)))
    if dislikes:
        d_ = " and ".join(exclusion_name(x) for x in dislikes)
        parts.append(pk.pick("profile_dislike", P.NATURAL_DISLIKE).format(d=d_, D=P.cap(d_)))
    return " ".join(parts)


def merged_constraints(c: dict, profile: dict | None) -> dict:
    """What the solver sees: message constraints + the profile's hard and soft parts."""
    out = {k: v for k, v in c.items() if k not in ("diet_text", "exclude_text") and v}
    diets = list(c.get("diet_text", []))
    excl = list(c.get("exclude_text", []))
    if profile:
        if profile.get("diet"):
            diets.append(profile["diet"])
        for a in profile.get("allergies", []):
            (diets if a in DIET_RULES else excl).append(a)
        if profile.get("likes"):
            out["likes"] = list(profile["likes"])
        if profile.get("dislikes"):
            out["dislikes"] = list(profile["dislikes"])
    if diets:
        out["diet"] = sorted(set(diets))
    if excl:
        out["exclude"] = sorted(set(excl))
    return out


def render_request(kind: str | None, dish_text: str | None, servings: int | None, pk: P.Picker) -> str:
    srv = ""
    if servings:
        srv = (pk.pick("srv_one", P.SRV_ONE) if servings == 1 else pk.pick("srv", P.SRV).format(n=servings))
    if kind == "specific":
        return pk.pick("specific_req", P.SPECIFIC_REQ).format(dish=dish_text, srv=srv)
    return pk.pick("open_req", P.OPEN_REQ).format(srv=srv)


def assemble(parts: dict, rng: random.Random) -> str:
    """parts: pantry, request, constraints(list), profile."""
    cons = parts.get("constraints", [])[:]
    rng.shuffle(cons)
    seq = [parts["pantry"], parts.get("request", ""), " ".join(cons)]
    order = rng.randrange(4)
    if order == 1:
        seq = [parts.get("request", ""), parts["pantry"], " ".join(cons)]
    elif order == 2:
        seq = [parts["pantry"], " ".join(cons), parts.get("request", "")]
    elif order == 3:
        seq = [" ".join(cons), parts["pantry"], parts.get("request", "")]
    if parts.get("profile"):
        seq = ([parts["profile"]] + seq) if rng.random() < 0.6 else (seq + [parts["profile"]])
    sep = "\n" if "\n" in parts["pantry"] else " "
    text = sep.join(p for p in seq if p).strip()
    r = rng.random()
    if r < 0.06:
        text = text.lower()
    elif r < 0.10:
        text = text.rstrip(".?!")
    return text


def natural_request(kind, dish, servings, pk):
    suffix = "" if not servings else (" for one" if servings==1 else f" for {servings} people")
    bank=P.NATURAL_SPECIFIC if kind=="specific" else P.NATURAL_OPEN
    return pk.pick("natural_specific" if kind=="specific" else "natural_open",bank).format(dish=dish,srv=suffix)


def assemble_natural(parts, items, pk, rng):
    # Entire request structures. No household profiles, invented events or new constraints.
    inventory = _join(items)
    profile = parts.get("profile") or ""
    constraints = " ".join(parts.get("constraints",[]))
    req = parts.get("request") or ""
    pattern=pk.pick("natural_structure",P.NATURAL_STRUCTURE)
    text=pattern.format(inventory=inventory, lines="\n".join("- "+x for x in items),
                        request=req, constraints=constraints, profile=profile)
    text=re.sub(r" +"," ",text).strip()
    text=re.sub(r" *\n *","\n",text)
    text=re.sub(r"\n{3,}","\n\n",text)
    if rng.random()<.07: text=text.lower()
    return text


# ======================================================================================
# gold output
# ======================================================================================
def _unit_word(item: str) -> str:
    return INGREDIENTS[item].unit


def _qty(q: float):
    return int(q) if float(q).is_integer() else round(q, 1)


def render_steps(recipe: Recipe, plan: Plan, names: dict[str, str]) -> list[str]:
    from .knowledge_base import PLACEHOLDER
    slot_to_item = {u["slot"]: u["item"] for u in plan.used}
    used = plan.used_items
    out = []
    liquid_subs = [s for s, i in plan.substitutions if INGREDIENTS[i].unit == "ml" and INGREDIENTS[s].unit != "ml"]
    for text, cond in recipe.steps:
        if ("rice", "cooked rice") in plan.substitutions:  # leftover rice only needs warming
            text = text.replace("Cook the {rice}.", "Warm the {rice}.")
        for s in liquid_subs:  # "melt the olive oil" -> "heat the olive oil"
            text = text.replace("Melt the {" + s + "}", "Heat the {" + s + "}").replace("melted {" + s + "}", "{" + s + "}")
        if cond and cond not in used:
            continue
        missing = [ph for ph in P_findall(text) if ph not in slot_to_item]
        if missing:
            continue
        t = PLACEHOLDER.sub(lambda m: names.get(slot_to_item[m.group(1)], slot_to_item[m.group(1)]), text)
        out.append(_DUP_WORD.sub(r"\1", t))
    return out


_DUP_WORD = re.compile(r"\b(\w+) \1\b")


def plural_name(item: str, names: dict) -> str:
    ing = INGREDIENTS[item]
    nm = names.get(item)
    if nm and nm.endswith("s"):
        return nm
    plur = [a for a in ing.aliases if a.endswith("s") and a not in ing.generic]
    return item if item.endswith("s") or not plur else plur[0]


def P_findall(text):
    from .knowledge_base import PLACEHOLDER
    return PLACEHOLDER.findall(text)


def nice_qty(item: str, q: float, have: float | None) -> float:
    """Preserve the solver reference amount exactly."""
    return q  # keep solver quantity exactly; no conflicting second rounding


def gold_recipe(plan: Plan, names: dict[str, str], pantry: dict | None = None) -> dict:
    r = RECIPES[plan.recipe]
    ings = [{"name": names.get(u["item"], u["item"]),
             "quantity": _qty(nice_qty(u["item"], u["qty"], (pantry or {}).get(u["item"]))),
             "unit": _unit_word(u["item"])} for u in plan.used]
    return {"title": r.name, "servings": plan.servings, "time_minutes": r.total_time,
            "active_minutes": r.active_time, "ingredients": ings, "steps": render_steps(r, plan, names)}


def _join(xs: list[str]) -> str:
    xs = [x for x in xs if x]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _nm(item, names):
    return names.get(item, exclusion_name(item))


def blocker_sentence(b: dict, recipe: Recipe, names: dict, plan: Plan, rng: random.Random, limit=None) -> str:
    n = plan.servings
    s = "serving" if n == 1 else "servings"
    if b["type"] == "missing_ingredient":
        it = _nm(b["item"], names)
        alts = [exclusion_name(a) for a in b.get("alternatives", [])][:3]
        if b.get("forbidden"):
            return (f"it needs {it}, which doesn't fit your {b['forbidden']} requirement" if b["forbidden"] in DIET_RULES else
                    f"it needs {it}, which you can't eat") + (
                       f", and you have no allowed substitute ({' or '.join(alts)})" if alts else "")
        base = rng.choice([f"you don't have any {it}", f"your list has no {it}", f"it needs {it}, which you don't have"])
        return base + (f" (or a substitute such as {' or '.join(alts)})" if alts else "")
    if b["type"] == "insufficient_quantity":
        u = INGREDIENTS[b["item"]].unit
        it = _nm(b["item"], names)
        if u == "pcs":
            pn = plural_name(b["item"], names)
            return (f"you need {fmt_qty(b['need'])} {pn if b['need'] != 1 else it} for {n} {s} "
                    f"but only have {str(round(b['have'], 8))}")
        return f"you need {fmt_qty(b['need'])} {u} of {it} for {n} {s} but only have {str(round(b['have'], 8))} {u}"
    c = b["constraint"]
    if c in DIET_RULES:
        return f"it needs {_nm(b['item'], names)}, which doesn't fit your {c} requirement"
    if c == "exclude":
        return f"it needs {_nm(b['item'], names)}, which you can't or won't eat"
    if c == "max_time":
        extra = f" because it needs {recipe.passive}" if recipe.passive else ""
        return f"it takes about {recipe.total_time} minutes in total{extra}, more than your {limit}-minute limit"
    if c == "no_oven":
        return "it has to be baked in the oven"
    if c == "no_cook":
        return "it has to be cooked, and you asked for a no-cook dish"
    if c == "max_active_time":
        return f"it needs {recipe.active_time} minutes of active work, exceeding your hands-on time limit"
    if c in Q.METHODS:
        return f"the reference recipe conflicts with your {c.replace('_', ' ')} equipment requirement"
    if c in Q.TEXTURES:
        return f"the reference recipe is not tagged as {c} in texture"
    if c in Q.FLAVORS:
        return f"the reference recipe is not tagged as {c}"
    return "it is not a main course" if c == "main" else f"it is not a {c} dish"


def merge_blockers(bl: list[dict]) -> list[dict]:
    """One sentence per item: two slots short of the same item (kidney beans for the beans AND for the
    'any canned beans' slot) become one blocker with the summed need."""
    out: dict = {}
    for b in bl:
        key = (b["type"], b.get("item"), b.get("constraint"))
        if key in out and b["type"] == "insufficient_quantity":
            out[key] = dict(out[key], need=out[key]["need"] + b["need"])
        elif key not in out:
            out[key] = b
    return list(out.values())


def yes_details(plan: Plan, names: dict, profile: dict | None, rng: random.Random) -> str:
    out = []
    for slot, item in plan.substitutions:
        out.append(rng.choice([f"Use your {_nm(item, names)} instead of {exclusion_name(slot)}.",
                               f"Use the {_nm(item, names)} you have in place of {exclusion_name(slot)}."]))
    skipped = [d["item"] for d in plan.dropped]
    if skipped:
        nm = _join([exclusion_name(x) for x in skipped[:3]])
        out.append(rng.choice([f"Leave out the {nm}; {'they are' if len(skipped) > 1 else 'it is'} optional.",
                               f"Skip the optional {nm}."]))
    if plan.pref_conflicts:
        out.append(f"Note that it contains {_join([exclusion_name(x) for x in plan.pref_conflicts])}, which you prefer to avoid.")
    r = RECIPES[plan.recipe]
    if r.passive:
        out.append(f"Plan ahead: it needs {r.passive}.")
    return " ".join(out)


def make_gold_output(ex: dict, rng: random.Random) -> dict:
    g = ex["gold"]
    if g["label"] == "invalid":
        return {"status": "invalid_input", "reason": rng.choice(INVALID_REASONS[ex["category"].removeprefix("invalid_")])}
    names = ex["pantry_names"]
    plan = Plan(**g["plan"]) if g.get("plan") else None
    if ex["request_type"] == "specific":
        recipe = RECIPES[plan.recipe]
        shown = ex["requested_dish_text"]
        if g["label"] == "yes":
            head = rng.choice([f"Yes, you can make {recipe.name.lower()} for {plan.servings}.",
                               f"Yes - you have everything for {recipe.name.lower()} ({plan.servings} "
                               f"serving{'s' if plan.servings > 1 else ''}).",
                               f"Yes, {recipe.name.lower()} works with what you have."])
            if plan.servings != (ex["servings"] or plan.servings):
                head += f" It is made as a whole batch, which gives {plan.servings} servings."
            expl = (head + " " + yes_details(plan, names, ex.get("profile"), rng)).strip()
            return {"status": "ok", "request_type": "specific", "can_cook": "yes", "dish": recipe.name,
                    "explanation": expl, "recipe": gold_recipe(plan, names, ex["pantry"])}
        reasons = [blocker_sentence(b, recipe, names, plan, rng, ex["constraints"].get("max_time"))
                   for b in merge_blockers(g["blockers"])[:3]]
        if ex.get("request_kind") == "family" and shown.lower() != recipe.name.lower():
            expl = (f"No, you can't make any kind of {shown} with what you have. The closest option, "
                    f"{recipe.name.lower()}, fails because " + _join(reasons) + ".")
        else:
            expl = f"No, you can't make {recipe.name.lower()}: " + _join(reasons) + "."
        return {"status": "ok", "request_type": "specific", "can_cook": "no", "dish": recipe.name,
                "explanation": expl, "recipe": None}
    if g["label"] == "yes":
        recipe = RECIPES[plan.recipe]
        others = [x.lower() for x in g["feasible"] if x != recipe.name][:2]
        expl = rng.choice([f"Yes, you can make {recipe.name.lower()}.", f"Yes - {recipe.name.lower()} is a good fit.",
                           f"Yes, I suggest {recipe.name.lower()}."])
        if ex.get("profile", {}) and ex["profile"].get("likes") and set(ex["profile"]["likes"]) & plan.used_items:
            expl += f" It uses {_join([exclusion_name(x) for x in sorted(set(ex['profile']['likes']) & plan.used_items)])}, which you like."
        if others:
            expl += f" Other options: {_join(others)}."
        if ex["servings"] and plan.servings != ex["servings"]:
            expl += f" It is made as a whole batch, which gives {plan.servings} servings."
        expl = (expl + " " + yes_details(plan, names, ex.get("profile"), rng)).strip()
        return {"status": "ok", "request_type": "open", "can_cook": "yes", "dish": recipe.name,
                "explanation": expl, "recipe": gold_recipe(plan, names, ex["pantry"])}
    return {"status": "ok", "request_type": "open", "can_cook": "no", "dish": None,
            "explanation": g["open_no_reason"], "recipe": None}


INVALID_REASONS = {
    "off_topic": ["The request is not about cooking with your ingredients.",
                  "This question is not about what you can cook from your ingredients."],
    "no_ingredients": ["No ingredients were listed; please list what you have with quantities.",
                       "You didn't tell me what ingredients you have."],
    "missing_quantities": ["Some ingredients have no quantity; please give an amount for each one.",
                           "At least one ingredient is listed without a quantity."],
    "unrealistic_quantity": ["At least one quantity is negative or unrealistic for a home kitchen.",
                             "One of the quantities is not realistic for a home kitchen."],
    "non_food_items": ["The list contains items that are not food.", "Some of the listed items are not food."],
    "non_food_request": ["The requested item is not a food dish.", "What you want to make is not food."],
    "non_english": ["Only English input is supported.", "Please write your request in English."],
    "gibberish": ["The input is empty or not understandable.", "I couldn't understand the input."],
}


# ======================================================================================
# pantry construction
# ======================================================================================
def random_amount(ing: Ingredient, rng: random.Random) -> float:
    return Q.realistic_amount(ing, rng)


def boundary_factor(rng) -> float:
    r = rng.random()
    if r < 0.22:
        return rng.uniform(1.0, 1.12)     # just enough (boundary, YES side)
    if r < 0.85:
        return rng.uniform(1.2, 3.0)
    return rng.uniform(3.0, 6.0)


def pantry_for_recipe(r: Recipe, srv, rng, n_distract=(0, 5), exclude=frozenset(), p_opt=0.6,
                      p_sub=0.25, avoid=frozenset()) -> dict[str, float]:
    factor, _ = scale_info(r, srv)
    pantry = {}
    for it in r.items:
        need = it.qty * factor
        if it.role == "opt" and rng.random() > p_opt:
            continue
        item = it.item
        if it.role == "sub" and rng.random() < p_sub:
            from .solver import convert_qty
            mem = [m for m in SUB_GROUPS[it.group] if m != it.item and m not in avoid and m not in exclude]
            if mem:
                item = rng.choice(mem)
                need = convert_qty(it.item, item, need, it.group) or need
        if item in exclude or item in avoid:
            continue
        need = math.ceil(need) if INGREDIENTS[item].unit == "pcs" else need
        pantry[item] = min(INGREDIENTS[item].max_home, pantry.get(item, 0) + Q.sufficient_amount(INGREDIENTS[item], need, rng))
    add_distractors(pantry, rng, n_distract, exclude | avoid)
    return pantry


def add_distractors(pantry, rng, n_range, exclude=frozenset()):
    # Co-occurrence from reference recipes, not a household/scenario model.
    peers = set()
    for r in RECIPES.values():
        if len(set(r.ingredients) & set(pantry)) >= 2:
            peers.update(r.ingredients)
    count = rng.randint(*n_range)
    for _ in range(count):
        others = [i for i in INGREDIENTS if i not in pantry and i not in exclude]
        if not others: break
        related = [i for i in others if i in peers]
        ing = rng.choice(related if related and rng.random()<.72 else others)
        pantry[ing] = random_amount(INGREDIENTS[ing], rng)


def substantial(item: str) -> bool:
    return not INGREDIENTS[item].seasoning


# ======================================================================================
# profile
# ======================================================================================
ALLERGY_CHOICES = ["nut-free", "egg-free", "dairy-free", "peanut-free", "tree-nut-free", "sesame-free", "soy-free", "fish-free", "shellfish-free"]
LIKE_CHOICES = ["mushrooms", "spinach", "avocados", "salmon", "chicken breast", "tofu", "bananas", "strawberries",
                "feta cheese", "garlic", "bell peppers", "cheddar cheese", "canned chickpeas", "eggs", "pasta",
                "potatoes", "tomatoes", "dark chocolate", "rolled oats", "shrimp", "broccoli", "zucchini"]
DISLIKE_CHOICES = ["cilantro", "mushrooms", "onions", "bell peppers", "eggplant", "spinach", "tofu", "zucchini",
                   "canned tuna", "feta cheese", "broccoli", "cabbage", "kale", "raisins", "garlic", "celery",
                   "mint", "sweetcorn", "chili peppers", "coconut milk"]


def random_profile(rng: random.Random) -> dict:
    p: dict = {}
    if rng.random() < 0.35:
        p["diet"] = rng.choice(["vegetarian", "vegan", "gluten-free", "dairy-free"])
    if rng.random() < 0.35:
        p["allergies"] = rng.sample(ALLERGY_CHOICES, 1)
    if rng.random() < 0.5:
        p["likes"] = rng.sample(LIKE_CHOICES, rng.randint(1, 2))
    if rng.random() < 0.6:
        p["dislikes"] = rng.sample(DISLIKE_CHOICES, rng.randint(1, 2))
    restrictions = [p["diet"]] if p.get("diet") else []
    restrictions += p.get("allergies",[])
    if p.get("likes"):
        p["likes"] = [i for i in p["likes"] if not any(INGREDIENTS[i].flags & DIET_RULES[d] or d in INGREDIENTS[i].ambiguous for d in restrictions)]
    p["dislikes"] = [d for d in p.get("dislikes", []) if d not in p.get("likes", [])]
    if not p["dislikes"]:
        p.pop("dislikes")
    if not p:
        p["dislikes"] = [rng.choice(DISLIKE_CHOICES)]
    return p


# ======================================================================================
# structured sample -> rendered example (+ re-parse and solver labelling)
# ======================================================================================
def ambiguous_for(pantry: dict, cons: dict) -> bool:
    diets = set(cons.get("diet", []))
    return any(INGREDIENTS[i].ambiguous & diets for i in pantry)


def build_example(spec: dict, rng: random.Random, split: str) -> dict | None:
    """spec: category, request_type, kind/name/dish_text (specific), pantry, cons (message constraints),
    profile, servings, zero_items (rendered as quantity 0), open_no_reason."""
    pk = P.Picker(rng, split)
    names, items, parsed = {}, [], {}
    style = rng.choice(["metric","metric","us","mixed"])
    surface_style = rng.choice(["short","words","words"])
    order = list(spec["pantry"])
    rng.shuffle(order)
    surfaces = {}
    for ing_name in order:
        ing = INGREDIENTS[ing_name]
        if spec["pantry"][ing_name] > ing.max_home + 1e-8: return None
        if spec.get("frozen_surfaces"):
            record = dict(spec["frozen_surfaces"][ing_name])
            disp = record["name"]
        else:
            record = Q.surface(ing, spec["pantry"][ing_name], rng, style)
            disp = display_name(ing, record["quantity"] if ing.unit=="pcs" else 2, rng)
            record["name"] = disp
        names[ing_name] = disp
        parsed[ing_name] = record["base"]
        record["text"] = Q.render_surface(record, disp, surface_style)
        surfaces[ing_name] = record
        items.append(record["text"])
    for z in spec.get("zero_items", []):
        items.insert(rng.randrange(len(items) + 1), f"0 {z}")
    if not parsed: return None
    cons_text = render_constraints(spec["cons"], pk)
    profile = spec.get("profile")
    no_request = spec["request_type"] == "open" and rng.random() < 0.08
    req = "" if no_request else natural_request(spec["request_type"], spec.get("dish_text"), spec.get("servings"), pk)
    parts = {"pantry": "", "request": req, "constraints": cons_text,
             "profile": render_profile(profile, pk, rng) if profile else None}
    if no_request and spec.get("servings"):
        parts["constraints"] = parts["constraints"] + [f"It's for {spec['servings']} "
                                                       f"{'person' if spec['servings'] == 1 else 'people'}."]
    text = assemble_natural(parts, items, pk, rng)

    cons = merged_constraints(spec["cons"], profile)
    if ambiguous_for(parsed, cons):
        return None
    srv = spec.get("servings")
    gold: dict = {"blockers": [], "dish": None}
    ok_plan, ok_all = choose_open_dish(parsed, cons, srv)
    gold["feasible"] = [p.recipe for p in ok_all]
    if spec["request_type"] == "specific":
        plan = resolve_request(spec["kind"], spec["name"], parsed, cons, srv)
        gold.update(label="yes" if plan.feasible else "no", blockers=plan.blockers, dish=plan.recipe,
                    plan=plan.__dict__)
    else:
        gold["label"] = "yes" if ok_plan else "no"
        if ok_plan:
            gold.update(dish=ok_plan.recipe, plan=ok_plan.__dict__)
        else:
            gold["open_no_reason"] = spec.get("open_no_reason")
    return {"input_text": text, "input_valid": True, "category": spec["category"],
            "request_type": spec["request_type"], "request_kind": spec.get("kind"),
            "requested_dish": spec.get("name"), "requested_dish_text": spec.get("dish_text"),
            "servings": srv, "pantry": parsed, "pantry_names": names, "surface_inventory": surfaces, "zero_items": spec.get("zero_items", []),
            "constraints": cons, "message_constraints": {k: v for k, v in spec["cons"].items() if v},
            "profile": profile, "gold": gold, "template_ids": pk.ids, "tags": list(spec.get("tags", []))}


def blocker_kind(b: dict) -> str:
    if b["type"] == "constraint_conflict" or b.get("forbidden"):
        return "constraint"
    return b["type"]


WANT = {"specific_yes": "yes", "open_yes": "yes", "specific_no_missing": "missing_ingredient",
        "specific_no_insufficient": "insufficient_quantity", "specific_no_constraint": "constraint",
        "open_no": "no"}


def accept(ex: dict | None, category: str) -> bool:
    if ex is None:
        return False
    g = ex["gold"]
    want = WANT[category]
    if want in ("yes", "no"):
        return g["label"] == want
    if g["label"] != "no":
        return False
    kinds = {blocker_kind(b) for b in g["blockers"]}
    return kinds == {want}  # keep categories pure => clean per-category metrics


# ======================================================================================
# category samplers -> spec
# ======================================================================================
def _servings(rng) -> int | None:
    return rng.choice([None, None, None, 1, 2, 2, 3, 4, 4, 6])


def _pick_request(rng, p_family=0.3) -> tuple[str, str, str, Recipe]:
    """(kind, name, dish_text, a variant recipe of it)."""
    multi = [f for f in FAMILIES.values() if len(f.variants) > 1]
    if rng.random() < p_family:
        fam = rng.choice(multi)
        return "family", fam.name, rng.choice(fam.aliases), RECIPES[rng.choice(fam.variants)]
    r = rng.choice(list(RECIPES.values()))
    fam = FAMILIES[r.family]
    kind = "variant"
    text = rng.choice(r.aliases) if rng.random() < 0.4 else r.name.lower()
    if len(fam.variants) == 1 and rng.random() < 0.4:
        text = rng.choice(fam.aliases)
    return kind, r.name, text, r


def satisfied_constraints(r: Recipe, pantry: dict, rng, k_max=6, open_req=False) -> dict:
    pool = []
    diets = sorted(d for d in DIET_RULES if not any(INGREDIENTS[i].flags & DIET_RULES[d] or d in INGREDIENTS[i].ambiguous for i in r.ingredients if i in pantry))
    if diets: pool.append(("diet_text", rng.sample(diets,min(len(diets),rng.choice([1,1,1,2])))))
    fs=sorted(Q.flavors(r)-{r.taste})
    pool.append(("taste",rng.choice(fs) if fs and rng.random()<.75 else r.taste))
    ts=sorted(Q.textures(r))
    if ts: pool.append(("texture",rng.choice(ts)))
    meals=[m for m in r.meals if m in P.MEAL]
    if meals: pool.append(("meal",rng.choice(meals)))
    pool.append(("max_time",int(math.ceil((r.total_time+rng.choice([0,5,10,20]))/5)*5)))
    pool.append(("max_active_time",int(math.ceil((r.active_time+rng.choice([0,5,10]))/5)*5)))
    pool.append(("method",rng.choice([m for m in Q.METHODS if Q.method_ok(r,m)])))
    excl=[i for i in pantry if i not in r.ingredients and substantial(i)]
    excl_opt=[it.item for it in r.optional_items() if it.item in pantry]
    if excl or excl_opt: pool.append(("exclude_text",rng.sample(excl_opt+excl,min(len(excl_opt+excl),rng.choice([1,1,2])))))
    k=rng.choices([0,1,2,3,4,5,6],[12,19,23,22,14,7,3])[0]
    return dict(rng.sample(pool,min(k,len(pool),k_max)))


def spec_specific_yes(rng):
    kind, name, text, r = _pick_request(rng)
    srv = _servings(rng)
    pantry = pantry_for_recipe(r, srv, rng)
    cons = satisfied_constraints(r, pantry, rng)
    return {"request_type": "specific", "kind": kind, "name": name, "dish_text": text, "servings": srv,
            "pantry": pantry, "cons": cons}


def _substantial_slots(r: Recipe):
    return [it for it in r.required_items() if substantial(it.item)]


def spec_specific_no_missing(rng):
    kind, name, text, r = _pick_request(rng, p_family=0.15)
    slots = _substantial_slots(r)
    if not slots:
        return None
    slot = rng.choice(slots)
    gone = {slot.item} | (set(SUB_GROUPS[slot.group]) if slot.role == "sub" else set())
    srv = _servings(rng)
    pantry = pantry_for_recipe(r, srv, rng, avoid=frozenset(gone))
    spec = {"request_type": "specific", "kind": kind, "name": name, "dish_text": text, "servings": srv,
            "pantry": pantry, "cons": satisfied_constraints(r, pantry, rng, k_max=1)}
    if rng.random() < 0.1:
        spec["zero_items"] = [slot.item]
        spec["tags"] = ["zero_quantity"]
    return spec


def spec_specific_no_insufficient(rng):
    kind, name, text, r = _pick_request(rng, p_family=0.0)
    srv = _servings(rng)
    tags = []
    if rng.random() < 0.3:  # enough for the default servings, but more servings were asked for
        pantry = pantry_for_recipe(r, None, rng, p_sub=0.0)
        for it in r.required_items():
            if it.item in pantry:
                pantry[it.item] = it.qty * rng.uniform(1.0, 1.3)
        srv = r.servings * rng.choice([2, 3]) if r.scalable else r.servings * 2
        tags.append("servings_scaling")
    else:
        pantry = pantry_for_recipe(r, srv, rng, p_sub=0.0)
        factor, _ = scale_info(r, srv)
        slots = [s for s in _substantial_slots(r)]
        if not slots:
            return None
        s = rng.choice(slots)
        need = s.qty * factor
        if rng.random() < 0.45:
            ratio = rng.uniform(0.85, 0.97)
            tags.append("near_boundary")
        else:
            ratio = rng.uniform(0.2, 0.8)
        if INGREDIENTS[s.item].unit == "pcs":
            need = math.ceil(need - 1e-9)
            if need < 2:
                return None
            have = min(need - 1, max(1, int(need * ratio)))
        else:
            have = need * ratio
        pantry[s.item] = have
        if s.role == "sub":  # no other member may rescue it
            for m in SUB_GROUPS[s.group]:
                if m != s.item:
                    pantry.pop(m, None)
    return {"request_type": "specific", "kind": kind, "name": name, "dish_text": text, "servings": srv,
            "pantry": pantry, "cons": {}, "tags": tags}


PASSIVE = [r for r in RECIPES.values() if r.passive]


def spec_specific_no_constraint(rng):
    kind, name, text, r = _pick_request(rng, p_family=0.1)
    if PASSIVE and rng.random() < 0.15:  # "only 30 minutes" for a dish that needs 12 h of soaking / 4 h of chilling
        r = rng.choice(PASSIVE)
        kind, name, text = "variant", r.name, rng.choice(r.aliases)
        if r.total_time >= 20:
            srv = _servings(rng)
            cons = {"max_time": int(_round_to(max(10, r.active_time + rng.choice([0, 5, 10, 20])), 5))}
            if cons["max_time"] < r.total_time:
                return {"request_type": "specific", "kind": kind, "name": name, "dish_text": text, "servings": srv,
                        "pantry": pantry_for_recipe(r, srv, rng), "cons": cons, "profile": None, "tags": ["passive_time"]}
    srv = _servings(rng)
    pantry = pantry_for_recipe(r, srv, rng)
    opts = []
    flags_slots = [it for it in r.required_items() if INGREDIENTS[it.item].flags]
    if flags_slots:
        it = rng.choice(flags_slots)
        bad = sorted(d for d in DIET_RULES if INGREDIENTS[it.item].flags & DIET_RULES[d])
        if bad:
            opts.append(("diet", rng.choice(bad)))
    sub_slots = _substantial_slots(r)
    if sub_slots:
        opts.append(("exclude", rng.choice(sub_slots).item))
    if r.total_time >= 20:
        opts.append(("time", None))
    if r.method == "oven":
        opts.append(("no_oven", None))
    if r.method != "no_cook":
        opts.append(("no_cook", None))
    opts.extend(("method_extra",m) for m in Q.METHODS if not Q.method_ok(r,m) and m not in ("no_oven","no_cook"))
    opts.append(("taste",rng.choice([t for t in Q.FLAVORS if t not in Q.flavors(r)])))
    opts.append(("texture",rng.choice([t for t in Q.TEXTURES if t not in Q.textures(r)])))
    if r.active_time>5: opts.append(("active_time",max(1,r.active_time-5)))
    if not opts:
        return None
    kind_c, val = rng.choice(opts)
    cons, profile, tags = {}, None, []
    if kind_c == "diet":
        if rng.random() < 0.35 and val in ALLERGY_CHOICES:
            profile = {"allergies": [val]}
            tags.append("profile_allergy")
        elif rng.random() < 0.2 and val in ("vegan", "vegetarian", "gluten-free", "dairy-free"):
            profile = {"diet": val}
            tags.append("profile_diet")
        else:
            cons["diet_text"] = [val]
    elif kind_c == "exclude":
        cons["exclude_text"] = [val]
    elif kind_c == "time":
        cons["max_time"] = int(_round_to(min(r.total_time - 5, max(5, r.active_time + rng.choice([0, 5, 10]))
                                             if r.passive else r.total_time * rng.uniform(0.3, 0.8)), 5))
        if cons["max_time"] >= r.total_time:
            return None
        if r.passive:
            tags.append("passive_time")
    elif kind_c in ("taste", "texture"):
        cons[kind_c] = val
    elif kind_c == "active_time":
        cons["max_active_time"] = val
    else:
        cons["method"] = val if kind_c == "method_extra" else kind_c
    return {"request_type": "specific", "kind": kind, "name": name, "dish_text": text, "servings": srv,
            "pantry": pantry, "cons": cons, "profile": profile, "tags": tags}


def spec_open_yes(rng):
    r = rng.choice(list(RECIPES.values()))
    srv = _servings(rng)
    pantry = pantry_for_recipe(r, srv, rng, n_distract=(0, 4))
    tags = []
    if rng.random() < 0.3:
        r2 = rng.choice(list(RECIPES.values()))
        for k, v in pantry_for_recipe(r2, srv, rng, n_distract=(0, 0)).items():
            pantry[k] = max(pantry.get(k, 0), v)
        tags.append("two_recipes")
    cons = satisfied_constraints(r, pantry, rng, k_max=6, open_req=True)
    return {"request_type": "open", "servings": srv, "pantry": pantry, "cons": cons, "tags": tags}


DIET_WORD = {"vegan": "animal products", "vegetarian": "meat or fish", "gluten-free": "gluten",
             "dairy-free": "dairy", "nut-free": "nuts", "egg-free": "eggs"}


def spec_open_no(rng):
    seasonings = [i for i, x in INGREDIENTS.items() if x.seasoning and not x.flags and not x.ambiguous]
    strategy = rng.choice(["diet", "diet", "allergy", "no_cook"])
    cons, profile, tags = {}, None, [f"open_no_{strategy}"]
    if strategy in ("diet", "allergy"):
        diet = rng.choice(["vegan", "vegetarian", "gluten-free", "dairy-free"] if strategy == "diet" else
                          ["nut-free", "egg-free", "dairy-free", "gluten-free"])
        violating = [i for i, x in INGREDIENTS.items() if x.flags & DIET_RULES[diet] and substantial(i)]
        main = rng.sample(violating, min(len(violating), rng.randint(2, 5)))
        if strategy == "allergy":
            profile = {"allergies": [diet]}
            if rng.random() < 0.5:
                profile["dislikes"] = [rng.choice(DISLIKE_CHOICES)]
            reason_word = P.ALLERGEN_WORD[diet]
            reason = (f"No. Everything substantial you have contains {reason_word}, which you are allergic to; "
                      f"without those items only seasonings are left, which is not enough for a dish.")
        else:
            if rng.random() < 0.3:
                profile = {"diet": diet}
            else:
                cons["diet_text"] = [diet]
            reason = (f"No. All of your main ingredients contain {DIET_WORD[diet]}, so nothing {diet} can be made; "
                      f"without them only seasonings are left, which is not enough for a dish.")
    else:
        raw = [i for i, x in INGREDIENTS.items() if x.needs_cooking]
        main = rng.sample(raw, rng.randint(2, 4))
        cons["method"] = "no_cook"
        reason = ("No. Your main ingredients all need cooking, and you can't cook; the rest are seasonings, "
                  "which are not enough for a dish.")
    names = main + rng.sample(seasonings, rng.randint(1, 3))
    pantry = {n: random_amount(INGREDIENTS[n], rng) for n in dict.fromkeys(names)}
    return {"request_type": "open", "servings": _servings(rng), "pantry": pantry, "cons": cons, "profile": profile,
            "open_no_reason": reason, "tags": tags}


SPEC = {"specific_yes": spec_specific_yes, "specific_no_missing": spec_specific_no_missing,
        "specific_no_insufficient": spec_specific_no_insufficient,
        "specific_no_constraint": spec_specific_no_constraint, "open_yes": spec_open_yes, "open_no": spec_open_no}


def maybe_add_profile(spec: dict, rng) -> None:
    if spec.get("profile") is None and rng.random() < P_PROFILE:
        prof = random_profile(rng)
        spec["profile"] = prof
        spec.setdefault("tags", []).append("profile")


def gen_valid(category: str, rng: random.Random, split: str, tries: int = 300) -> tuple[dict, dict]:
    for _ in range(tries):
        spec = SPEC[category](rng)
        if spec is None:
            continue
        spec["category"] = category
        maybe_add_profile(spec, rng)
        ex = build_example(spec, rng, split)
        if accept(ex, category):
            spec["frozen_surfaces"] = ex["surface_inventory"]
            return ex, spec
    raise RuntimeError(f"could not generate {category}")


def counterfactual(spec: dict, ex: dict, rng, split) -> dict | None:
    """Same pantry and request, ONLY the profile changes, and the gold answer changes."""
    for _ in range(20):
        s2 = json.loads(json.dumps(spec))
        prof = dict(s2.get("profile") or {})
        if ex["gold"]["label"] == "yes":
            used = ex["gold"]["plan"]["used"]
            flags = sorted({f for u in used for f in INGREDIENTS[u["item"]].flags})
            mode = rng.choice(["allergy", "dislike"] if ex["request_type"] == "open" else ["allergy"])
            if mode == "allergy":
                cands = [d for d in ALLERGY_CHOICES if INGREDIENTS and any(f in DIET_RULES[d] for f in flags)]
                if not cands:
                    return None
                prof["allergies"] = sorted(set(prof.get("allergies",[]) + [rng.choice(cands)]))
            else:
                main = [u["item"] for u in used if substantial(u["item"])]
                if not main:
                    return None
                prof["dislikes"] = sorted(set(prof.get("dislikes",[]) + [rng.choice(main)]))
                prof["likes"] = [x for x in prof.get("likes",[]) if x not in prof["dislikes"]]
        else:
            return None
        s2["profile"] = prof
        s2["tags"] = list(s2.get("tags", [])) + ["counterfactual"]
        ex2 = build_example(s2, rng, split)
        if ex2 is None:
            continue
        if (ex2["gold"]["label"], ex2["gold"]["dish"]) != (ex["gold"]["label"], ex["gold"]["dish"]):
            ex2["category"] = (ex2["category"] if ex2["gold"]["label"] == ex["gold"]["label"] else
                               ("specific_no_constraint" if ex2["request_type"] == "specific" else "open_no"))
            if ex2["gold"]["label"] == "no" and ex2["request_type"] == "specific":
                if {blocker_kind(b) for b in ex2["gold"]["blockers"]} != {"constraint"}:
                    continue
            if ex2["gold"]["label"] == "no" and ex2["request_type"] == "open":
                continue  # an open NO must come from a provable strategy, not from a profile tweak
            return ex2
    return None


# ======================================================================================
# invalid inputs
# ======================================================================================
OFF_TOPIC = [
    "What's the capital of France?", "Write me a poem about the ocean.", "How do I fix a flat bicycle tire?",
    "Can you help me with my Python homework? My loop never ends.", "Who won the World Cup in 2018?",
    "Translate 'good morning' into Japanese.", "What's the weather like tomorrow?", "Explain quantum entanglement simply.",
    "Recommend a good sci-fi movie.", "How many legs does a spider have?", "Summarize the plot of Hamlet.",
    "What is 17 times 23?", "How do I change my car's oil?", "Give me tips for a job interview.",
    "Tell me a joke about cats.", "What's the best way to learn guitar?", "How far is the moon from the earth?",
    "Write a cover letter for a software engineering job.", "How do I reset my router?", "What stocks should I buy this year?",
    "What's the history of pizza?", "How many calories are in a banana?", "Which restaurant in Paris is best?",
    "Is coffee bad for my health?", "Who invented the sandwich?", "What wine goes well with steak?",
    "How do I become a professional chef?", "Why do onions make you cry?", "How do I clean my oven?",
    "What's a good name for my bakery?", "Plan a 3-day trip to Rome.", "How do I train my puppy to sit?",
    "Write a haiku about autumn.", "What year did World War II end?", "How do I grow tomatoes on a balcony?",
    "Which blender should I buy?", "Explain how a refrigerator works.", "Can you recommend a diet to lose weight fast?",
    "What's the difference between baking soda and baking powder?", "How long does milk last in the fridge?",
    "Help me write a birthday message for my mom.", "What is the speed of light?", "How do I sharpen a kitchen knife?",
    "Who is the best chef in the world?", "What's trending on social media today?", "How do I fix a leaking tap?",
    "Is a tomato a fruit or a vegetable?", "Give me a workout plan.", "What's the meaning of life?",
    "How do I make my sourdough starter more active?",
]
OFF_TOPIC_PREFIX = ["", "", "Hi! ", "Quick question: ", "Hey, ", "Please help: ", "I need help. ", "Hello. ",
                    "Random question - ", "Sorry to bother you, "]
OFF_TOPIC_SUFFIX = ["", "", " Thanks!", " Please answer briefly.", " Thank you.", " Cheers.", " ASAP please."]
NO_INGREDIENT_REQ = ["Can I make {dish}?", "What can I cook for dinner tonight?", "Is it possible to make {dish}?",
                     "I want to make {dish}. Can I?", "What should I cook? {cons}", "Give me a recipe for {dish}.",
                     "Can I make something {taste}?", "Suggest a quick dinner.", "What's a good breakfast idea?",
                     "I'm hungry. What can I make?", "Help me plan a meal for {n} people.", "Can I cook {dish} tonight?",
                     "Do you think I could make {dish}?", "What can I bake this weekend?", "Any ideas for lunch?"]
NON_ENGLISH = [
    "Tengo {n} huevos, 200 g de harina y 1 litro de leche. ¿Qué puedo cocinar?",
    "J'ai {n} oeufs, 300 g de farine et du beurre. Qu'est-ce que je peux préparer ?",
    "Ich habe {n} Eier, 500 ml Milch und 200 g Mehl. Was kann ich kochen?",
    "יש לי {n} ביצים, 200 גרם קמח וליטר חלב. מה אפשר להכין?",
    "Ho {n} uova, 250 g di pasta e 100 g di parmigiano. Posso fare la carbonara?",
    "Tenho {n} ovos, 2 tomates e 1 cebola. O que posso fazer para o jantar?",
    "У меня есть {n} яйца, 200 г муки и молоко. Что я могу приготовить?",
    "لدي {n} بيضات و200 غرام من الطحين. ماذا يمكنني أن أطبخ؟",
    "我有{n}个鸡蛋和200克面粉。我可以做什么？", "卵が{n}個と牛乳が500mlあります。何が作れますか？",
    "Ik heb {n} eieren, 200 gram bloem en melk. Wat kan ik maken?", "Mam {n} jajka, 300 g mąki i mleko. Co mogę ugotować?",
    "Elimde {n} yumurta, 200 gram un ve süt var. Ne pişirebilirim?", "Έχω {n} αυγά και 200 γραμμάρια αλεύρι. Τι μπορώ να μαγειρέψω;",
    "Jag har {n} ägg, 2 tomater och lite ost. Vad kan jag laga?", "मेरे पास {n} अंडे और 200 ग्राम आटा है। मैं क्या बना सकता हूँ?",
    "Tengo {n} tomates, una cebolla y 300 g de arroz. ¿Puedo hacer algo para cenar?",
    "Avec {n} pommes de terre et 200 g de fromage, je peux faire quoi ?",
    "Ich habe {n} Bananen und 100 g Haferflocken. Kann ich Pfannkuchen machen?",
    "יש לי {n} עגבניות, מלפפון וגבינה. אפשר להכין סלט?",
]


def _gibberish(rng: random.Random) -> str:
    kind = rng.randrange(5)
    if kind == 0:
        return "".join(rng.choice("qwertyuiopasdfghjklzxcvbnm ") for _ in range(rng.randint(8, 40))).strip() or "qwer"
    if kind == 1:
        return rng.choice(["???", "...", "!!!!", "-", "#$%^&*", "0000", "?!", "~~~", ":)", "...?"])
    if kind == 2:
        return " ".join(rng.choice(["blorp", "fizz", "zzz", "lorem", "ipsum", "wub", "glarp", "snerk"]) for _ in range(5))
    if kind == 3:
        return "".join(rng.choice("0123456789 ,.;") for _ in range(rng.randint(6, 25))).strip() or "0"
    return rng.choice(["asdf", "hmm", "ok", "test", "hello?", "aaaaaaa", "jjjjj", "idk"])


def _heldout_list(lst: list, split: str, rng) -> object:
    """Fixed-text pools (off-topic questions, foreign sentences...) are split 70/30 by ITEM, so a test
    input never repeats a train question with a different greeting around it."""
    k = max(1, round(len(lst) * 0.3))
    return rng.choice(lst[-k:] if split == "test" else lst[:-k])


def gen_invalid(category: str, rng: random.Random, split: str) -> dict:
    pk = P.Picker(rng, split)
    r = rng.choice(list(RECIPES.values()))
    meta = {"pantry": {}, "pantry_names": {}, "constraints": {}, "message_constraints": {}, "servings": None,
            "requested_dish": None, "requested_dish_text": None, "request_type": None, "request_kind": None,
            "profile": None, "tags": []}

    def valid_items(k_lo=2, k_hi=6, substantial_only=False):
        pool = [i for i in INGREDIENTS if substantial(i)] if substantial_only else list(INGREDIENTS)
        ings = rng.sample(pool, rng.randint(k_lo, k_hi))
        out = []
        for name in ings:
            ing = INGREDIENTS[name]
            q, unit, _, noun = render_amount(ing, random_amount(ing, rng), rng)
            out.append(fmt_item(q, unit, noun or display_name(ing, float(q) if unit == "" else 2, rng), pk))
        return ings, out

    req = render_request(rng.choice(["specific", "open"]), r.name.lower(), None, pk)
    if category == "off_topic":
        text = rng.choice(OFF_TOPIC_PREFIX) + _heldout_list(OFF_TOPIC, split, rng) + rng.choice(OFF_TOPIC_SUFFIX)
    elif category == "no_ingredients":
        text = _heldout_list(NO_INGREDIENT_REQ, split, rng).format(
            dish=r.name.lower(), taste=rng.choice(["sweet", "savory", "spicy", "healthy"]),
            cons=rng.choice(P.DIET["vegan"]), n=rng.randint(2, 6))
    elif category == "missing_quantities":
        ings, items = valid_items(2, 6)
        cand = [k for k, n in enumerate(ings) if substantial(n)]
        if not cand:
            return gen_invalid(category, rng, split)
        for idx in rng.sample(cand, rng.randint(1, len(cand))):
            items[idx] = rng.choice(["", "", "some ", "a bit of ", "a lot of ", "a few "]) + display_name(INGREDIENTS[ings[idx]], 2, rng)
        text = assemble({"pantry": render_pantry(items, pk, rng), "request": req, "constraints": []}, rng)
    elif category == "unrealistic_quantity":
        ings, items = valid_items()
        idx = rng.randrange(len(ings))
        ing = INGREDIENTS[ings[idx]]
        if rng.random() < 0.3:
            q = "-" + fmt_qty(random_amount(ing, rng))
            meta["tags"] = ["negative"]
        else:
            q = fmt_qty(_round_to(ing.max_home * rng.uniform(20, 500), 10 if ing.unit != "pcs" else 1))
        unit = "" if ing.unit == "pcs" else ing.unit
        if unit == "g" and float(q.lstrip("-")) >= 10000 and rng.random() < 0.5:
            q, unit = fmt_qty(round(float(q) / 1000)), "kg"
        items[idx] = fmt_item(q, unit, display_name(ing, 2, rng), pk)
        text = assemble({"pantry": render_pantry(items, pk, rng), "request": req, "constraints": []}, rng)
    elif category == "non_food_items":
        _, items = valid_items(0, 3)
        for nf in rng.sample(NON_FOOD_ITEMS, rng.randint(1, 3)):
            k_ = rng.randint(1, 6)
            nf = re.sub(r'^(a|an) ', '', nf)
            items.append(f"{k_} {nf + 's' if k_ > 1 and not nf.endswith('s') else nf}")
        rng.shuffle(items)
        text = assemble({"pantry": render_pantry(items, pk, rng), "request": req, "constraints": []}, rng)
    elif category == "non_food_request":
        _, items = valid_items()
        ask = rng.choice(["Can I make {x}?", "How do I build {x} with this?", "Can I cook {x}?", "Could I craft {x}?",
                          "Is it possible to make {x} from these?"]).format(x=_heldout_list(NON_FOOD_REQUESTS, split, rng))
        text = assemble({"pantry": render_pantry(items, pk, rng), "request": ask, "constraints": []}, rng)
    elif category == "non_english":
        text = _heldout_list(NON_ENGLISH, split, rng).format(n=rng.randint(2, 12))
    elif category == "gibberish":
        text = _gibberish(rng)
    else:
        raise ValueError(category)
    return {"input_text": text, "input_valid": False, "category": "invalid_" + category, **meta,
            "gold": {"label": "invalid", "feasible": [], "blockers": [], "dish": None}, "template_ids": pk.ids}


# ======================================================================================
# negative (incorrect) outputs
# ======================================================================================
def _dump(o) -> str:
    return json.dumps(o, ensure_ascii=False)


def make_negatives(ex: dict, gold: dict, rng: random.Random, k: int) -> list[dict]:
    label = ex["gold"]["label"]
    cands: dict = {}
    g = json.loads(_dump(gold))

    def broken_json():
        s = _dump(gold)
        mode = rng.randrange(4)
        if mode == 0:
            return s[: int(len(s) * rng.uniform(0.4, 0.9))]
        if mode == 1:
            return "Sure! Here is my answer:\n```json\n" + s + "\n```"
        if mode == 2:
            return str(gold)
        return gold.get("explanation") or gold.get("reason") or "Invalid input."
    cands["broken_format"] = broken_json

    if label == "invalid":
        def answered_anyway():
            r = rng.choice(list(RECIPES.values()))
            plan = resolve(r, {it.item: it.qty * 3 for it in r.items}, {}, None)
            return _dump({"status": "ok", "request_type": "open", "can_cook": "yes", "dish": r.name,
                          "explanation": f"You can make {r.name.lower()}.", "recipe": gold_recipe(plan, {})})

        def answered_no():
            return _dump({"status": "ok", "request_type": "open", "can_cook": "no", "dish": None,
                          "explanation": "You do not have enough ingredients.", "recipe": None})

        def schema_violation():
            return _dump(rng.choice([{"status": "invalid", "reason": gold["reason"]}, {"error": "invalid input"},
                                     {"status": "INVALID_INPUT"}]))
        cands.update(answered_anyway=answered_anyway, answered_no=answered_no, schema_violation=schema_violation)
    else:
        def false_invalid():
            return _dump({"status": "invalid_input", "reason": rng.choice(rng.choice(list(INVALID_REASONS.values())))})

        def schema_violation():
            o = json.loads(_dump(gold))
            mode = rng.randrange(4)
            if mode == 0:
                o.pop("explanation")
            elif mode == 1:
                o["can_cook"] = rng.choice(["maybe", "Yes!", True])
            elif mode == 2:
                o["recipe"] = None if o["recipe"] else {"title": o["dish"] or "Something", "steps": []}
            else:
                if o.get("recipe"):
                    o["recipe"]["servings"] = True
                else:
                    o["request_type"] = "general"
            return _dump(o)
        cands.update(false_invalid=false_invalid, schema_violation=schema_violation)
        pantry, names = ex["pantry"], ex["pantry_names"]
        inv = {v: k for k, v in names.items()}
        if label == "yes":
            def wrong_decision():
                ing = rng.choice(g["recipe"]["ingredients"])["name"]
                return _dump({**g, "can_cook": "no", "recipe": None, "explanation": f"No, you don't have enough {ing}."})

            def hallucinated_ingredient():
                o = json.loads(_dump(g))
                extra = rng.choice([i for i in INGREDIENTS if i not in pantry and not INGREDIENTS[i].seasoning])
                o["recipe"]["ingredients"].append({"name": extra, "quantity": 2 if INGREDIENTS[extra].unit == "pcs" else 100,
                                                   "unit": INGREDIENTS[extra].unit})
                return _dump(o)

            def quantity_exceeded():
                o = json.loads(_dump(g))
                xs = [x for x in o["recipe"]["ingredients"] if inv.get(x["name"]) in pantry]
                x = rng.choice(xs)
                x["quantity"] = round(pantry[inv[x["name"]]] * rng.uniform(1.6, 3.0) + 1, 1)
                return _dump(o)

            def unconvertible_unit():  # A1: an amount that cannot be checked
                o = json.loads(_dump(g))
                xs = [x for x in o["recipe"]["ingredients"] if x["unit"] == "pcs" and
                      not INGREDIENTS[inv.get(x["name"], "eggs") if inv.get(x["name"]) else "eggs"].g_per_ml]
                if not xs:
                    return None
                x = rng.choice(xs)
                x["unit"], x["quantity"] = "cup", rng.choice([3, 5, 10, 50])
                return _dump(o)

            def duplicate_lines():  # A2: each line fits, the sum does not
                o = json.loads(_dump(g))
                xs = [x for x in o["recipe"]["ingredients"] if inv.get(x["name"]) in pantry]
                x = rng.choice(xs)
                have = pantry[inv[x["name"]]]
                tol = 0.02 * have + (0 if INGREDIENTS[inv[x["name"]]].unit == "pcs" else 0.5)
                k_ = math.floor((have + tol) / max(x["quantity"], 1e-6)) + 1
                if k_ > 8:
                    return None
                o["recipe"]["ingredients"] += [dict(x) for _ in range(k_ - 1)]
                return _dump(o)

            def steps_only_ingredient():  # A3: used in the steps but never listed (and not owned)
                o = json.loads(_dump(g))
                extra = rng.choice([i for i in INGREDIENTS if i not in pantry and not INGREDIENTS[i].seasoning])
                o["recipe"]["steps"].insert(rng.randrange(len(o["recipe"]["steps"]) + 1),
                                            f"Add 100 g of {INGREDIENTS[extra].aliases[0]} and stir.")
                return _dump(o)

            def incomplete_known_dish():  # A4: drop a required ingredient of the named dish
                o = json.loads(_dump(g))
                used_items = [u["item"] for u in ex["gold"]["plan"]["used"]]
                req = [u for u in ex["gold"]["plan"]["used"] if u["role"] == "req" or (u["role"] == "sub" and not any(
                    m in used_items and m != u["item"] for m in SUB_GROUPS.get(RECIPES[ex["gold"]["plan"]["recipe"]].group_of(u["slot"]), {})))]
                if len(req) < 2:
                    return None
                u = rng.choice(req)
                nm = names.get(u["item"], u["item"])
                o["recipe"]["ingredients"] = [x for x in o["recipe"]["ingredients"] if x["name"] != nm]
                o["recipe"]["steps"] = [s for s in o["recipe"]["steps"] if nm not in s] or ["Mix and serve."]
                return _dump(o)

            def generic_swap():  # A6: a specific item of the same kind the user does NOT have
                o = json.loads(_dump(g))
                for x in o["recipe"]["ingredients"]:
                    c = inv.get(x["name"])
                    if c:
                        for grp in SUB_GROUPS.values():
                            if c in grp:
                                alt = [m for m in grp if m not in pantry and INGREDIENTS[m].unit == INGREDIENTS[c].unit]
                                if alt:
                                    x["name"] = rng.choice(alt)
                                    return _dump(o)
                return None

            cands.update(wrong_decision=wrong_decision, hallucinated_ingredient=hallucinated_ingredient,
                         quantity_exceeded=quantity_exceeded, unconvertible_unit=unconvertible_unit,
                         duplicate_lines=duplicate_lines, steps_only_ingredient=steps_only_ingredient,
                         incomplete_known_dish=incomplete_known_dish, generic_swap=generic_swap)
            c = ex["constraints"]
            if c.get("diet") or c.get("exclude") or c.get("max_time") or c.get("method") or ex["servings"]:
                def constraint_violation():
                    o = json.loads(_dump(g))
                    opts = [m for m, ok in [("time", c.get("max_time")), ("method", c.get("method")),
                                            ("servings", ex["servings"]), ("exclude", c.get("exclude")),
                                            ("diet", c.get("diet"))] if ok]
                    m = rng.choice(opts)
                    if m == "time":
                        o["recipe"]["time_minutes"] = c["max_time"] + rng.choice([10, 20, 30])
                    elif m == "method":
                        o["recipe"]["steps"].append(rng.choice(["Bake in the oven at 200C for 20 minutes.",
                                                                "Warm everything gently in a pan for 3 minutes."]
                                                               if c["method"] == "no_cook" else
                                                               ["Bake in the oven at 200C for 20 minutes."]))
                    elif m == "servings":
                        o["recipe"]["servings"] = o["recipe"]["servings"] + rng.choice([1, 2, 4])
                    else:
                        if m == "exclude":
                            bad = c["exclude"][0]
                        else:
                            viol = [i for i, x in INGREDIENTS.items() if x.flags & DIET_RULES[c["diet"][0]]]
                            bad = rng.choice([i for i in viol if i in pantry] or viol)
                        o["recipe"]["ingredients"].append({"name": names.get(bad, bad), "quantity": 1,
                                                           "unit": INGREDIENTS[bad].unit})
                    return _dump(o)
                cands["constraint_violation"] = constraint_violation
            if ex["request_type"] == "specific":
                def wrong_dish():
                    allowed = dish_aliases(ex["request_kind"], ex["requested_dish"])
                    others = [r for r in RECIPES.values() if not any(a in r.name.lower() for a in allowed)]
                    other = rng.choice(others)
                    o = json.loads(_dump(g))
                    plan = resolve(other, {it.item: it.qty * 3 for it in other.items}, {}, ex["servings"])
                    o["recipe"] = gold_recipe(plan, {})
                    return _dump(o)
                cands["wrong_dish"] = wrong_dish
        else:  # label == "no"
            def wrong_decision():
                if ex["requested_dish"]:
                    plan = resolve_request(ex["request_kind"], ex["requested_dish"], pantry, {}, ex["servings"])
                    r = RECIPES[plan.recipe]
                else:
                    r = rng.choice(list(RECIPES.values()))
                plan = resolve(r, {**{it.item: it.qty * 3 for it in r.items}, **pantry}, {}, ex["servings"])
                return _dump({**g, "can_cook": "yes", "dish": r.name, "explanation": f"Yes, you can make {r.name.lower()}.",
                              "recipe": gold_recipe(plan, names)})
            cands["wrong_decision"] = wrong_decision
            if ex["request_type"] == "specific":
                def wrong_reason():
                    o = json.loads(_dump(g))
                    o["explanation"] = rng.choice(["No, you can't make it.", "No, this won't work, sorry.",
                                                   "No, it is too complicated."])
                    return _dump(o)
                cands["wrong_reason"] = wrong_reason

    if label == "yes":
        def insufficient_recipe_amount():
            o = json.loads(_dump(gold))
            required = [u for u in ex["gold"]["plan"]["used"] if u["role"] != "opt" and u["qty"]>1]
            if not required: return None
            u=rng.choice(required)
            x=next(x for x in o["recipe"]["ingredients"] if x["name"]==names[u["item"]])
            x["quantity"]=1 if x["unit"]=="pcs" else max(.01,round(x["quantity"]*.1,2))
            return _dump(o)
        cands["insufficient_recipe_amount"] = insufficient_recipe_amount
    first = "wrong_decision" if "wrong_decision" in cands else "answered_anyway"
    rest = [t for t in cands if t != first]
    rng.shuffle(rest)
    out = [{"error_type": first, "output": cands[first]()}]
    for t in rest:
        if len(out) >= k:
            break
        o = cands[t]()
        if o is not None:
            out.append({"error_type": t, "output": o})
    return out[:k]


# ======================================================================================
# top level
# ======================================================================================
def category_targets(n: int) -> dict[str, float]:
    t = {}
    for lab, cats in (("yes", YES_CATEGORIES), ("no", NO_CATEGORIES)):
        tot = sum(cats.values())
        for c, w in cats.items():
            t[c] = n * LABEL_SHARES[lab] * w / tot
    for c in INVALID_CATEGORIES:
        t[c] = n * LABEL_SHARES["invalid"] / len(INVALID_CATEGORIES)
    return t


def generate_dataset(n: int, n_negatives: int = 4, seed: int = 42, test_frac: float = 0.3) -> list[dict]:
    """`n` = number of INPUTS (paraphrase / counterfactual siblings included).

    The next category is always the one furthest below its target share (counted in examples, so
    siblings are accounted for); the split is decided per GROUP, keeping ~test_frac of every
    category's groups in test."""
    rng = random.Random(seed)
    targets = category_targets(n)
    have: Counter = Counter()
    groups_by_cat: Counter = Counter()
    test_by_cat: Counter = Counter()
    data, seen = [], set()
    gid = 0
    while len(data) < n:
        cat = max(targets, key=lambda c: ((targets[c] - have[c]) / targets[c], rng.random()))
        k = groups_by_cat[cat]
        split = "test" if test_by_cat[cat] < round((k + 1) * test_frac) else "train"
        group = []
        for _attempt in range(50):
            if cat in VALID_CATEGORIES:
                ex, spec = gen_valid(cat, rng, split)
            else:
                ex, spec = gen_invalid(cat, rng, split), None
            if ex["input_text"].strip().lower() not in seen:
                break
        else:
            raise RuntimeError(f"could not generate a unique {cat}")
        group.append(ex)
        if spec is not None and rng.random() < P_PARAPHRASE:  # same content, new phrasing
            for _ in range(10):
                ex2 = build_example(dict(spec, tags=list(spec.get("tags", [])) + ["paraphrase"]), rng, split)
                if ex2 and ex2["pantry"] == ex["pantry"] and ex2["gold"] == ex["gold"] and ex2["input_text"].strip().lower() not in seen \
                        and ex2["input_text"].strip().lower() != ex["input_text"].strip().lower():
                    ex2["category"] = ex["category"]
                    group.append(ex2)
                    break
        if spec is not None and rng.random() < P_COUNTERFACTUAL:
            ex3 = counterfactual(spec, ex, rng, split)
            if ex3 and ex3["input_text"].strip().lower() not in seen and all(ex3["input_text"].strip().lower() != e["input_text"].strip().lower() for e in group):
                group.append(ex3)
        groups_by_cat[cat] += 1
        test_by_cat[cat] += split == "test"
        for e in group[:n-len(data)]:
            seen.add(e["input_text"].strip().lower())
            have[e["category"].removeprefix("invalid_")] += 1
            e["group_id"] = f"g{gid:05d}"
            e["split"] = split
            gold = make_gold_output(e, rng)
            e["gold_output"] = _dump(gold)
            from .verifier import verify
            negs = []
            for _ in range(12):
                if len(negs) >= n_negatives: break
                for neg in make_negatives(e, gold, rng, max(n_negatives, 4)):
                    if not verify(e, neg["output"])["task_success"] and all(x["output"] != neg["output"] for x in negs):
                        negs.append(neg)
                        if len(negs) >= n_negatives: break
            e["negatives"] = negs
            data.append(e)
        gid += 1
    for i, ex in enumerate(data):
        ex["id"] = f"ex_{i:05d}"
    return data


def split_dataset(data: list[dict]) -> tuple[list, list]:
    return [e for e in data if e["split"] == "train"], [e for e in data if e["split"] == "test"]


def stratified_split(data, test_frac=0.3, seed=42):  # kept for backwards compatibility
    return split_dataset(data)


def summarize(data: list[dict]) -> dict:
    return {"n": len(data), "n_groups": len({e["group_id"] for e in data}),
            "by_category": dict(sorted(Counter(e["category"] for e in data).items())),
            "by_label": dict(Counter(e["gold"]["label"] for e in data)),
            "tags": dict(Counter(t for e in data for t in e.get("tags", []))),
            "negatives_by_type": dict(Counter(n["error_type"] for e in data for n in e["negatives"]))}
