"""Ingredient lexicon and recipe knowledge base (loaded from kitchen_ai/kb/*.json).

The knowledge base (KB) is the *single source of truth* for the synthetic dataset: every
valid input is generated from it and its label is computed by `solver.py`, never guessed.

Data files (edit these, not this module)
----------------------------------------
kb/ingredients.json    ~145 ingredients: base unit, aliases, diet flags, densities ...
kb/substitutions.json  ingredient-level substitution groups (butter <-> oil for frying ...)
kb/recipes_*.json      recipe FAMILIES (e.g. "Omelette") with VARIANTS (e.g. "Cheese Omelette")

Ingredient fields
  unit         base unit: "g" (mass), "ml" (volume) or "pcs" (count)
  aliases      surface forms used for matching AND for rendering inputs
  generic      surface forms used ONLY for matching (too vague to render: "cheese", "stock")
  flags        meat fish dairy egg gluten nuts honey -> diet constraints (DIET_RULES)
  ambiguous    diets for which the product's status is uncertain (e.g. dark chocolate may
               contain milk). Examples whose label would depend on it are never generated.
  g_per_ml / g_per_piece   conversions between units (approximate kitchen values)
  max_home     largest plausible home amount (base unit); >= 20x is "unrealistic"
  seasoning    spice / condiment / baking aid: never the base of a dish
  needs_cooking  inedible raw (used for "no-cook" negatives)

Recipe item roles
  req  required: no such ingredient -> the dish cannot be made
  sub  required, but any member of its substitution group may replace it
  opt  optional: used if available, otherwise simply left out (never blocks)
"""
from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field

KB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kb")


# --------------------------------------------------------------------------------------
# Ingredients
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Ingredient:
    name: str
    unit: str
    aliases: tuple[str, ...] = ()       # includes the name itself; used for matching + rendering
    generic: tuple[str, ...] = ()       # matching only
    flags: frozenset[str] = frozenset()
    ambiguous: frozenset[str] = frozenset()
    max_home: float = 5000
    g_per_ml: float | None = None
    g_per_piece: float | None = None
    category: str = ""
    seasoning: bool = False
    needs_cooking: bool = False

    @property
    def display_names(self) -> tuple[str, ...]:
        return self.aliases


def _load_ingredients() -> dict[str, Ingredient]:
    with open(os.path.join(KB_DIR, "ingredients.json"), encoding="utf-8") as f:
        rows = json.load(f)
    out = {}
    for r in rows:
        assert r["name"] not in out, f"duplicate ingredient {r['name']}"
        out[r["name"]] = Ingredient(
            name=r["name"], unit=r["unit"], aliases=tuple(dict.fromkeys([r["name"]] + r.get("aliases", []))),
            generic=tuple(r.get("generic", [])), flags=frozenset(r.get("flags", [])),
            ambiguous=frozenset(r.get("ambiguous", [])), max_home=r.get("max_home", 5000),
            g_per_ml=r.get("g_per_ml"), g_per_piece=r.get("g_per_piece"), category=r.get("category", ""),
            seasoning=r.get("seasoning", False), needs_cooking=r.get("needs_cooking", False))
    return out


INGREDIENTS: dict[str, Ingredient] = _load_ingredients()

# Always-available staples (never required in the pantry, ignored by the verifier).
# Closed list, matched EXACTLY (see units.is_staple); it must agree with the system prompt.
STAPLES = {"water", "salt", "black pepper", "pepper", "sea salt", "table salt", "kosher salt",
           "ground black pepper", "salt and pepper"}

# Compound names whose head word is a DIFFERENT lexicon ingredient ("ice cream" is not heavy
# cream, "chicken stock cube" is not chicken breast ...). They map to "unknown" in the matcher.
# Names that are themselves KB ingredients/aliases are removed automatically below.
_BLOCKED = [
    "ice cream", "beef stock", "beef broth", "fish stock", "fish sauce", "rice milk", "chocolate milk",
    "peanut oil", "rice flour", "corn flour tortilla chips", "almond flour", "oat flour", "rice vinegar", "rice cakes",
    "butter beans", "onion powder", "egg whites", "egg yolks", "peanut sauce", "apple juice", "orange juice",
    "banana chips", "potato chips", "potato starch", "cheese sauce", "celery salt", "garlic salt", "coconut water",
    "rose water", "vanilla ice cream", "chocolate spread", "pasta sauce", "milk chocolate", "white chocolate",
    "cocoa butter", "peanut butter cups", "lemon curd", "cayenne pepper", "pepper sauce", "chicken nuggets",
    "fish fingers", "bread rolls", "burger buns", "hot dog buns", "corn chips", "tortilla chips", "egg rolls",
    "lemon juice", "lime juice", "lemon zest", "coconut cream", "cream of tartar", "almond extract",
    "tomato soup", "mushroom soup", "chicken soup", "beef jerky", "goat cheese", "blue cheese", "swiss cheese",
]
_ALL_ALIASES = {a for i in INGREDIENTS.values() for a in i.aliases + i.generic}
BLOCKED_COMPOUNDS = [b for b in _BLOCKED if b not in _ALL_ALIASES]

# Non-food items used to build "non_food_items" invalid inputs (train/test pools are split
# by data_gen, see HELDOUT).
NON_FOOD_ITEMS = [
    "batteries", "socks", "phone charger", "shampoo", "bleach", "soap bars", "pencils", "paper towels", "candles",
    "motor oil", "glue", "laundry detergent", "nails", "sunscreen", "light bulbs", "plastic bags", "screws",
    "toothpaste", "dish sponges", "aluminum foil", "rubber bands", "cat litter", "printer paper", "matches",
    "a hammer", "hand cream", "duct tape", "coins", "lip balm", "hair gel", "fabric softener", "a screwdriver",
]
NON_FOOD_REQUESTS = [
    "a car engine", "a wooden chair", "a website", "a birthday card", "a paper airplane", "a candle",
    "a bar of soap", "a sweater", "a spreadsheet", "a bookshelf", "a kite", "a necklace", "a bird house",
    "a lamp", "a scarf", "a sand castle", "a robot", "a flower pot", "a picture frame", "a pillow",
]

# --------------------------------------------------------------------------------------
# Constraints
# --------------------------------------------------------------------------------------
DIET_RULES: dict[str, set[str]] = {
    "vegan": {"meat", "fish", "dairy", "egg", "honey"},
    "vegetarian": {"meat", "fish"},
    "gluten-free": {"gluten"},
    "dairy-free": {"dairy"},
    "nut-free": {"nuts"},
    "egg-free": {"egg"},
}
DIET_RULES.update({"pescatarian": {"meat"}, "peanut-free": {"peanut"}, "tree-nut-free": {"tree_nut"},
                   "sesame-free": {"sesame"}, "soy-free": {"soy"}, "fish-free": {"finfish"},
                   "shellfish-free": {"shellfish"}})
TASTES = ["sweet", "savory", "spicy", "tangy", "chocolatey", "fruity", "garlicky", "umami", "herby", "nutty", "mild"]
MEALS = ["breakfast", "main", "dessert", "snack"]  # "main" is rendered as lunch/dinner; "side" also exists
METHODS = ["stovetop", "oven", "no_cook", "microwave"]
METHOD_CONSTRAINTS = ["no_oven", "no_cook"]

# --------------------------------------------------------------------------------------
# Substitution groups
# --------------------------------------------------------------------------------------
with open(os.path.join(KB_DIR, "substitutions.json"), encoding="utf-8") as _f:
    SUB_GROUPS: dict[str, dict[str, float]] = {k: v["members"] for k, v in json.load(_f).items()
                                               if not k.startswith("_")}

# --------------------------------------------------------------------------------------
# Recipes (families -> variants)
# --------------------------------------------------------------------------------------
PLACEHOLDER = re.compile(r"\{([a-z][a-z' \-]*)\}")


@dataclass(frozen=True)
class RecipeItem:
    item: str          # canonical ingredient (the reference member for role "sub")
    qty: float         # amount in the ingredient's base unit for `servings`
    role: str          # req | sub | opt
    group: str | None = None


@dataclass
class Recipe:
    name: str
    family: str
    servings: int
    active_time: int            # minutes of hands-on work
    total_time: int             # minutes from start to plate (incl. waiting / soaking / chilling)
    passive: str | None         # description of long passive time ("overnight in the fridge")
    taste: str
    meals: tuple[str, ...]
    method: str
    scalable: bool              # False = batch recipe (cakes, cookies): made in whole batches only
    items: tuple[RecipeItem, ...]
    steps: tuple[tuple[str, str | None], ...]   # (text, condition item or None)
    aliases: tuple[str, ...] = field(default_factory=tuple)

    # --- backwards-compatible views ---
    @property
    def ingredients(self) -> dict[str, float]:
        return {it.item: it.qty for it in self.items}

    @property
    def core(self) -> tuple[str, ...]:
        return tuple(it.item for it in self.items if it.role in ("req", "sub"))

    @property
    def time_min(self) -> int:
        return self.total_time

    def group_of(self, slot: str) -> str | None:
        return next((it.group for it in self.items if it.item == slot), None)

    def required_items(self) -> list[RecipeItem]:
        return [it for it in self.items if it.role in ("req", "sub")]

    def optional_items(self) -> list[RecipeItem]:
        return [it for it in self.items if it.role == "opt"]


@dataclass
class Family:
    name: str
    aliases: tuple[str, ...]
    variants: list[str]


def _expand_steps(raw_steps, fill: dict) -> list[tuple[str, str | None]]:
    out = []
    for s in raw_steps:
        if isinstance(s, str) and s.startswith("FILL"):
            val = fill.get(s)
            if val is None:
                continue
            vals = val if isinstance(val, list) else [val]
            out += _expand_steps(vals, {})
        elif isinstance(s, list):
            out.append((s[0], s[1]))
        else:
            out.append((s, None))
    return out


def _load_recipes() -> tuple[dict[str, Recipe], dict[str, Family]]:
    recipes, families = {}, {}
    for path in sorted(glob.glob(os.path.join(KB_DIR, "recipes_*.json"))):
        with open(path, encoding="utf-8") as f:
            fams = json.load(f)
        for fam in fams:
            d = fam["defaults"]
            vnames = []
            for v in fam["variants"]:
                base = v.get("base", fam["base"])
                raw_items = list(base) + list(v.get("extra", []))
                items = []
                seen = set()
                for row in raw_items:
                    item, qty, role = row[0], float(row[1]), row[2]
                    group = row[3] if len(row) > 3 else None
                    assert item in INGREDIENTS, f"{path}: unknown ingredient {item!r} in {v['name']!r}"
                    assert role in ("req", "sub", "opt"), (v["name"], row)
                    assert item not in seen, f"duplicate item {item} in {v['name']}"
                    if role == "sub":
                        assert group in SUB_GROUPS, f"unknown group {group!r} in {v['name']}"
                        assert item in SUB_GROUPS[group], f"{item} not a member of {group} ({v['name']})"
                    seen.add(item)
                    items.append(RecipeItem(item, qty, role, group))
                steps = _expand_steps(v.get("steps", fam["steps"]), v.get("fill", {}))
                get = lambda k: v.get(k, d.get(k))
                r = Recipe(name=v["name"], family=fam["family"], servings=get("servings"),
                           active_time=get("active"), total_time=get("total"), passive=get("passive"),
                           taste=get("taste"), meals=tuple(get("meals")), method=get("method"),
                           scalable=get("scalable"), items=tuple(items), steps=tuple(steps),
                           aliases=tuple(dict.fromkeys([v["name"].lower()] + [a.lower() for a in v.get("aliases", [])])))
                assert r.name not in recipes, f"duplicate recipe {r.name}"
                recipes[r.name] = r
                vnames.append(r.name)
            families[fam["family"]] = Family(fam["family"], tuple(a.lower() for a in fam["aliases"]), vnames)
    return recipes, families


RECIPES, FAMILIES = _load_recipes()

# Words in recipe steps that imply heat / an oven (used to check method constraints).
OVEN_WORDS = ["oven", "bake", "baked", "baking", "roast", "roasted", "roasting", "broil", "broiler"]

# --------------------------------------------------------------------------------------
# Dish lookup: a variant name/alias wins over a family alias.
# --------------------------------------------------------------------------------------
_VARIANT_ALIAS = {a: r.name for r in RECIPES.values() for a in r.aliases}
_FAMILY_ALIAS = {a: f.name for f in FAMILIES.values() for a in f.aliases}


def lookup_dish(dish: str) -> tuple[str, str] | None:
    """('variant', recipe_name) | ('family', family_name) | None"""
    d = dish.lower().strip()
    if d in _VARIANT_ALIAS:
        return "variant", _VARIANT_ALIAS[d]
    if d in _FAMILY_ALIAS:
        fam = _FAMILY_ALIAS[d]
        if len(FAMILIES[fam].variants) == 1:
            return "variant", FAMILIES[fam].variants[0]
        return "family", fam
    return None


def lookup_recipe(dish: str) -> Recipe | None:
    """Backwards compatible: a single recipe for a name (first variant for a family name)."""
    hit = lookup_dish(dish)
    if hit is None:
        return None
    kind, name = hit
    return RECIPES[name] if kind == "variant" else RECIPES[FAMILIES[name].variants[0]]


def dish_aliases(kind: str, name: str) -> set[str]:
    """All names that count as 'the requested dish' (used by the verifier's dish_match)."""
    if kind == "variant":
        r = RECIPES[name]
        out = set(r.aliases)
        if len(FAMILIES[r.family].variants) == 1:
            out |= set(FAMILIES[r.family].aliases)
        return out
    fam = FAMILIES[name]
    out = set(fam.aliases)
    for v in fam.variants:
        out |= set(RECIPES[v].aliases)
    return out
