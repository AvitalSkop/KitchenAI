"""Phase 4 - human-readable report of the knowledge base, for a manual audit.

Writes outputs/kb_report.md: every ingredient (unit, flags, ambiguous diets, densities, home maximum),
every substitution group (members and conversion ratios), and every recipe variant (servings, active /
total / passive time, method, taste, meals, items with roles, steps), plus sanity tables:
recipes per meal / method / taste, ingredients used by no recipe, recipe diets.

Usage: python scripts/09_kb_report.py [--out outputs/kb_report.md]
"""
import argparse
import os
from collections import Counter

import _common  # noqa: F401
from kitchen_ai.knowledge_base import DIET_RULES, FAMILIES, INGREDIENTS, RECIPES, SUB_GROUPS


def diets_of(r):
    flags = set().union(*(INGREDIENTS[it.item].flags for it in r.required_items()))
    return [d for d in DIET_RULES if not flags & DIET_RULES[d]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/kb_report.md")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    L = [f"# Kitchen AI knowledge base report\n\n{len(INGREDIENTS)} ingredients, {len(FAMILIES)} families, "
         f"{len(RECIPES)} recipe variants, {len(SUB_GROUPS)} substitution groups.\n"]
    used = Counter(it.item for r in RECIPES.values() for it in r.items)
    L.append("## Overview\n")
    for name, key in (("meal", lambda r: r.meals), ("method", lambda r: [r.method]), ("taste", lambda r: [r.taste])):
        c = Counter(x for r in RECIPES.values() for x in key(r))
        L.append(f"- recipes by {name}: " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    c = Counter(d for r in RECIPES.values() for d in diets_of(r))
    L.append("- recipes whose REQUIRED items fit a diet: " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    L.append(f"- passive-time recipes: {sum(bool(r.passive) for r in RECIPES.values())}; "
             f"batch (non-scalable): {sum(not r.scalable for r in RECIPES.values())}")
    unused = sorted(i for i in INGREDIENTS if not used[i])
    in_group = {m for mem in SUB_GROUPS.values() for m in mem}
    L.append(f"- ingredients that appear only as substitutes ({sum(u in in_group for u in unused)}): "
             f"{', '.join(u for u in unused if u in in_group) or '-'}")
    L.append(f"- ingredients used by no recipe at all (pantry distractors only): "
             f"{', '.join(u for u in unused if u not in in_group) or '-'}\n")

    L.append("## Ingredients\n\n| name | unit | category | flags | ambiguous for | g/ml | g/piece | max at home | aliases |\n|---|---|---|---|---|---|---|---|---|")
    for i in sorted(INGREDIENTS.values(), key=lambda x: (x.category, x.name)):
        L.append(f"| {i.name} | {i.unit} | {i.category}{' (seasoning)' if i.seasoning else ''} | {', '.join(sorted(i.flags))} | "
                 f"{', '.join(sorted(i.ambiguous))} | {i.g_per_ml or ''} | {i.g_per_piece or ''} | {i.max_home:g} | "
                 f"{', '.join(a for a in i.aliases if a != i.name)} |")
    L.append("\n## Substitution groups\n\n| group | members (ratio vs. reference) |\n|---|---|")
    for g, mem in sorted(SUB_GROUPS.items()):
        L.append(f"| {g} | {', '.join(f'{m} x{r:g}' for m, r in mem.items())} |")
    L.append("\n## Recipes\n")
    for fam in sorted(FAMILIES.values(), key=lambda f: f.name):
        L.append(f"### {fam.name}  \n_aliases: {', '.join(fam.aliases)}_\n")
        for v in fam.variants:
            r = RECIPES[v]
            L.append(f"**{r.name}** - serves {r.servings}{'' if r.scalable else ' (whole batch)'}, active {r.active_time} min, "
                     f"total {r.total_time} min{f' ({r.passive})' if r.passive else ''}, {r.method}, {r.taste}, "
                     f"{'/'.join(r.meals)}; fits: {', '.join(diets_of(r)) or '-'}  ")
            L.append("Items: " + "; ".join(f"{it.qty:g} {INGREDIENTS[it.item].unit} {it.item} [{it.role}"
                                            f"{':' + it.group if it.group else ''}]" for it in r.items) + "  ")
            L.append("Steps: " + " / ".join(f"{t}{f' (if {c})' if c else ''}" for t, c in r.steps) + "\n")
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
