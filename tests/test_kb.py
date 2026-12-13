"""Automatic consistency checks of the knowledge base (plan item 4).

These run on every change of kitchen_ai/kb/*.json and catch the kinds of errors found in
the review (wrong times, impossible quantities, steps that use missing ingredients, diet
mislabels, ambiguous aliases)."""
import re
from collections import Counter

import pytest

from kitchen_ai.knowledge_base import (DIET_RULES, FAMILIES, INGREDIENTS, OVEN_WORDS, PLACEHOLDER, RECIPES,
                                       SUB_GROUPS)
from kitchen_ai.solver import convert_qty, resolve
from kitchen_ai.units import to_grams

ALL = list(RECIPES.values())
HEAT = re.compile(r"\b(boil|fry|fried|frying|bake|roast|simmer|saute|grill|toast|melt|heat|microwave|cook|"
                  r"sear|brown|warm|stir-fry|poach)\w*", re.I)


@pytest.mark.parametrize("r", ALL, ids=lambda r: r.name)
def test_times(r):
    assert 1 <= r.active_time <= r.total_time <= 24 * 60
    # long waiting (soaking, rising, chilling) must be described
    if r.total_time - r.active_time >= 120:
        assert r.passive, f"{r.name}: long passive time without a description"


@pytest.mark.parametrize("r", ALL, ids=lambda r: r.name)
def test_has_required_items(r):
    assert r.required_items(), f"{r.name} has no required ingredient"


@pytest.mark.parametrize("r", ALL, ids=lambda r: r.name)
def test_steps_reference_only_recipe_items(r):
    items = {it.item for it in r.items}
    opts = {it.item for it in r.optional_items()}
    mentioned = set()
    for text, cond in r.steps:
        for ph in PLACEHOLDER.findall(text):
            assert ph in items, f"{r.name}: step uses {{{ph}}} which is not an ingredient"
            mentioned.add(ph)
            if ph in opts:
                assert cond == ph, f"{r.name}: optional {ph} used in an unconditional step"
        if cond:
            assert cond in opts, f"{r.name}: step condition {cond} is not an optional item"
    for it in r.required_items():
        assert it.item in mentioned, f"{r.name}: required {it.item} never used in the steps"
    for it in r.optional_items():
        assert it.item in mentioned, f"{r.name}: optional {it.item} never used in the steps"


@pytest.mark.parametrize("r", ALL, ids=lambda r: r.name)
def test_method_consistency(r):
    txt = " ".join(t for t, _ in r.steps).lower()
    if r.method == "no_cook":
        assert not HEAT.search(txt), f"{r.name}: no_cook recipe mentions heat: {HEAT.search(txt).group(0)}"
        for it in r.required_items():
            assert not INGREDIENTS[it.item].needs_cooking, f"{r.name}: no_cook uses raw {it.item}"
    if r.method == "oven":
        assert any(w in txt for w in OVEN_WORDS), f"{r.name}: oven recipe never mentions the oven"
    else:
        assert "oven" not in txt, f"{r.name}: non-oven recipe mentions the oven"


@pytest.mark.parametrize("r", ALL, ids=lambda r: r.name)
def test_plausible_quantities(r):
    grams = 0.0
    for it in r.items:
        g = to_grams(INGREDIENTS[it.item], it.qty)
        assert g is not None or INGREDIENTS[it.item].unit == "pcs", (r.name, it.item)
        grams += g or 0
        assert it.qty * 3 <= INGREDIENTS[it.item].max_home, f"{r.name}: {it.item} near the home maximum"
    per_serving = grams / r.servings
    assert 25 <= per_serving <= 1500, f"{r.name}: {per_serving:.0f} g per serving"


@pytest.mark.parametrize("r", ALL, ids=lambda r: r.name)
def test_substitutes_convertible(r):
    for it in r.items:
        if it.role == "sub":
            for m in SUB_GROUPS[it.group]:
                assert convert_qty(it.item, m, it.qty, it.group) is not None, (r.name, it.item, m)


@pytest.mark.parametrize("r", ALL, ids=lambda r: r.name)
def test_feasible_with_exact_pantry(r):
    pantry = {it.item: it.qty for it in r.items}
    p = resolve(r, pantry, {}, None)
    assert p.feasible and not p.substitutions and not p.dropped, (r.name, p.blockers)


@pytest.mark.parametrize("r", ALL, ids=lambda r: r.name)
def test_names_promise_diet(r):
    n = r.name.lower() + " " + " ".join(r.aliases)
    flags = set().union(*(INGREDIENTS[it.item].flags for it in r.required_items() if it.role == "req"))
    if "vegan" in n:
        assert not flags & DIET_RULES["vegan"], r.name
    if "vegetarian" in n or "veggie" in n:
        assert not flags & DIET_RULES["vegetarian"], r.name


def test_aliases_unique():
    c = Counter(a for r in ALL for a in r.aliases)
    assert not [a for a, k in c.items() if k > 1]
    fam = Counter(a for f in FAMILIES.values() for a in f.aliases)
    assert not [a for a, k in fam.items() if k > 1]


def test_size_targets():
    assert len(INGREDIENTS) >= 140
    assert len(FAMILIES) >= 60
    assert len(RECIPES) >= 145


@pytest.mark.parametrize("r", list(RECIPES.values()), ids=lambda r: r.name)
def test_step_literals_only_mention_required_items(r):
    """Words OUTSIDE placeholders must not name an ingredient the user might not have
    (back-references must use {item} so substitutions are rendered)."""
    from kitchen_ai.verifier import GENERIC_KIND, scan_text_ingredients
    from kitchen_ai.units import _norm
    must = {it.item for it in r.required_items()}
    for text, cond in r.steps:
        for m in scan_text_ingredients(PLACEHOLDER.sub(" ", text)):
            kind = {k for g, k in ((_norm(a), b) for a, b in GENERIC_KIND.items()) if g == m for k in k}
            if kind:
                pool = set().union(*(SUB_GROUPS[it.group] for it in r.required_items() if it.group)) | must
                assert kind & pool, f"{r.name}: '{m}' in '{text}'"
            else:
                assert m in must and not any(it.item == m and it.role == "sub" for it in r.items), \
                    f"{r.name}: literal '{m}' in '{text}'"
