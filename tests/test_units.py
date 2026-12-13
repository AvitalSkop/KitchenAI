"""Matcher / staple / unit tests, incl. the negative cases found in the review."""
import pytest

from kitchen_ai.knowledge_base import INGREDIENTS
from kitchen_ai.units import is_staple, match_ingredient, to_base


@pytest.mark.parametrize("name", ["water", "salt", "black pepper", "pepper", "sea salt", "Salt and pepper"])
def test_staples(name):
    assert is_staple(name)


@pytest.mark.parametrize("name", ["bell pepper", "red pepper", "chili pepper", "cayenne pepper", "coconut water",
                                  "garlic salt", "rose water", "ice cream"])
def test_not_staples(name):
    assert not is_staple(name)


# compound names must never fall back to their head word
@pytest.mark.parametrize("name,expected", [
    ("cream cheese", "cream cheese"), ("sour cream", "sour cream"), ("ice cream", None),
    ("chicken stock", "chicken stock"), ("beef stock", None), ("almond milk", "almond milk"),
    ("oat milk", "oat milk"), ("coconut oil", "coconut oil"), ("peanut oil", None), ("rice flour", None),
    ("rice noodles", "rice noodles"), ("corn tortillas", "corn tortillas"), ("butter beans", None),
    ("garlic powder", "garlic powder"), ("onion powder", None), ("egg whites", None), ("chocolate milk", None),
    ("cooked rice", "cooked rice"), ("dried chickpeas", "dried chickpeas"), ("frozen bananas", "frozen bananas"),
    ("crushed tomatoes", "canned tomatoes"), ("cherry tomatoes", "cherry tomatoes"), ("goat cheese", None),
])
def test_compounds(name, expected):
    assert match_ingredient(name) == expected


@pytest.mark.parametrize("name,canon", [("2 large eggs", "eggs"), ("grated parmesan", "parmesan"),
                                        ("extra virgin olive oil", "olive oil"), ("bell peppers", "bell peppers"),
                                        ("boneless chicken breasts", "chicken breast"), ("lemon juice", "lemons"),
                                        ("stock", "vegetable stock"), ("cheese", "cheddar cheese")])
def test_positive_matches(name, canon):
    assert match_ingredient(name) == canon


def test_every_alias_matches_its_ingredient():
    for ing in INGREDIENTS.values():
        for a in ing.aliases + ing.generic:
            assert match_ingredient(a) == ing.name, (a, ing.name, match_ingredient(a))


def test_conversions():
    assert to_base(INGREDIENTS["canned tomatoes"], 2, "cans") == 800
    assert to_base(INGREDIENTS["eggs"], 1, "dozen") == 12
    assert to_base(INGREDIENTS["eggs"], 1, "cup") is None          # unconvertible -> None, never a guess
    assert abs(to_base(INGREDIENTS["all-purpose flour"], 1, "cup") - 127.2) < 0.1
    assert to_base(INGREDIENTS["butter"], 1, "stick") == 113
