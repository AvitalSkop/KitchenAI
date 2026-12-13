"""Phase 4 - automatic dataset audit (run after 01_build_dataset.py). CPU only, ~1 minute.

Checks every exit criterion that a script can check and writes a report:
  1. distribution      label / category shares vs. the targets (must be within +-2 points)
  2. leakage           exact duplicate inputs across splits, near-duplicates (word 3-gram Jaccard >= 0.8,
                       MinHash-LSH candidates, verified exactly) across DIFFERENT groups in train vs test,
                       group ids that appear in both splits, held-out templates used in train
  3. invariants        * the gold label is recomputed from the stored pantry/constraints by the solver
                       * every gold output passes the verifier; every negative is rejected
                       * no ambiguous ingredient meets a diet it is ambiguous for
                       * no pantry amount is <= 0; every recipe amount <= pantry amount
                       * every NO for a specific request has at least one blocker
  4. review sheet      150 examples stratified by category (+ tags) -> review_sheet.csv / review_sheet.md,
                       with empty columns for the human reviewer (label_ok, recipe_ok, notes)

Usage: python scripts/08_audit_dataset.py --data data --out outputs/audit
Exit code 1 if any hard criterion fails.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict

import _common  # noqa: F401
from _common import read_jsonl, write_json
from kitchen_ai.data_gen import INVALID_CATEGORIES, LABEL_SHARES, NO_CATEGORIES, YES_CATEGORIES
from kitchen_ai.knowledge_base import INGREDIENTS
from kitchen_ai.phrasing import is_heldout
from kitchen_ai.solver import choose_open_dish, resolve_request
from kitchen_ai.verifier import verify

NEAR_DUP = 0.8


def shingles(text: str, k: int = 3) -> set[str]:
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def minhash(sh: set[str], n: int = 64) -> list[int]:
    hs = [int(hashlib.md5(s.encode()).hexdigest()[:15], 16) for s in sh] or [0]
    out = []
    for i in range(n):
        a, b = 2 * i + 1, 7919 * i + 13
        out.append(min((a * h + b) % (2 ** 61 - 1) for h in hs))
    return out


def near_duplicates(train, test):
    bands, rows = 16, 4
    sig = {e["id"]: minhash(shingles(e["input_text"])) for e in train + test}
    sh = {e["id"]: shingles(e["input_text"]) for e in train + test}
    buckets = defaultdict(list)
    for e in train:
        s = sig[e["id"]]
        for b in range(bands):
            buckets[(b, tuple(s[b * rows:(b + 1) * rows]))].append(e)
    hits = []
    for e in test:
        s = sig[e["id"]]
        cands = {c["id"]: c for b in range(bands) for c in buckets.get((b, tuple(s[b * rows:(b + 1) * rows])), [])}
        best = 0.0
        for c in cands.values():
            if c["group_id"] == e["group_id"]:
                continue
            a, bb = sh[e["id"]], sh[c["id"]]
            best = max(best, len(a & bb) / len(a | bb))
        if best >= NEAR_DUP:
            hits.append({"test_id": e["id"], "jaccard": round(best, 3), "category": e["category"]})
    return hits


def targets() -> dict:
    t = {"yes": LABEL_SHARES["yes"], "no": LABEL_SHARES["no"], "invalid": LABEL_SHARES["invalid"]}
    for lab, cats in (("yes", YES_CATEGORIES), ("no", NO_CATEGORIES)):
        for c, w in cats.items():
            t[c] = LABEL_SHARES[lab] * w / sum(cats.values())
    for c in INVALID_CATEGORIES:
        t["invalid_" + c] = LABEL_SHARES["invalid"] / len(INVALID_CATEGORIES)
    return t


def invariants(data):
    bad = defaultdict(list)
    for e in data:
        g = e["gold"]
        r = verify(e, e["gold_output"])
        if not r["task_success"]:
            bad["gold_fails_verifier"].append(e["id"])
        for n in e["negatives"]:
            if verify(e, n["output"])["task_success"]:
                bad["negative_accepted"].append(f"{e['id']}:{n['error_type']}")
        if not e["input_valid"]:
            continue
        c = e["constraints"]
        if any(v <= 0 for v in e["pantry"].values()):
            bad["non_positive_amount"].append(e["id"])
        diets = set(c.get("diet", []))
        if any(INGREDIENTS[i].ambiguous & diets for i in e["pantry"]):
            bad["ambiguous_diet"].append(e["id"])
        if e["request_type"] == "specific":
            p = resolve_request(e["request_kind"], e["requested_dish"], e["pantry"], c, e["servings"])
            if ("yes" if p.feasible else "no") != g["label"]:
                bad["label_not_reproducible"].append(e["id"])
            if g["label"] == "no" and not g["blockers"]:
                bad["no_without_blocker"].append(e["id"])
        else:
            best, _ = choose_open_dish(e["pantry"], c, e["servings"])
            if ("yes" if best else "no") != g["label"]:
                bad["label_not_reproducible"].append(e["id"])
        if g["label"] == "yes":
            for u in g["plan"]["used"]:
                if u["qty"] > e["pantry"][u["item"]] + 1e-6:
                    bad["plan_exceeds_pantry"].append(e["id"])
    return {k: {"count": len(v), "examples": v[:10]} for k, v in bad.items()}


def review_sheet(data, n, out, seed=0):
    rng = random.Random(seed)
    by_cat = defaultdict(list)
    for e in data:
        by_cat[e["category"]].append(e)
    cats = sorted(by_cat)
    per = {c: max(3, round(n * len(by_cat[c]) / len(data))) for c in cats}
    while sum(per.values()) > n:  # trim the biggest buckets
        c = max(per, key=per.get)
        per[c] -= 1
    picked = []
    for c in cats:
        pool = by_cat[c][:]
        rng.shuffle(pool)
        tagged = [e for e in pool if e.get("tags")]  # make sure the hard cases are represented
        pick = (tagged[: per[c] // 2] + [e for e in pool if e not in tagged[: per[c] // 2]])[: per[c]]
        picked += pick
    rows = []
    for e in picked:
        g = json.loads(e["gold_output"])
        rows.append({"id": e["id"], "category": e["category"], "tags": ",".join(e.get("tags", [])),
                     "input": e["input_text"], "gold_label": e["gold"]["label"], "dish": g.get("dish") or "",
                     "explanation": g.get("explanation") or g.get("reason", ""),
                     "recipe": json.dumps(g.get("recipe"), ensure_ascii=False) if g.get("recipe") else "",
                     "label_ok": "", "explanation_ok": "", "recipe_ok": "", "notes": ""})
    with open(os.path.join(out, "review_sheet.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "review_sheet.md"), "w", encoding="utf-8") as f:
        f.write("# Manual review sheet\n\nFor each example: is the label right? is the explanation right? "
                "is the recipe sensible and does it use only what the user has?\n\n")
        for r in rows:
            f.write(f"## {r['id']} - {r['category']} {('[' + r['tags'] + ']') if r['tags'] else ''}\n\n```\n{r['input']}\n```\n"
                    f"**Gold:** {r['gold_label']} {r['dish']}\n\n{r['explanation']}\n\n")
            if r["recipe"]:
                rec = json.loads(r["recipe"])
                f.write("Ingredients: " + "; ".join(f"{x['quantity']} {x['unit']} {x['name']}" for x in rec["ingredients"])
                        + "\n\nSteps:\n" + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(rec["steps"])) + "\n\n")
            f.write("- [ ] label ok  - [ ] explanation ok  - [ ] recipe ok  Notes:\n\n")
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs/audit")
    ap.add_argument("--review_n", type=int, default=150)
    ap.add_argument("--dist_tol", type=float, default=0.02,
                    help="allowed gap between target and actual shares (0.02 = 2 points; the smoke test's tiny dataset uses 0.06)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = read_jsonl(os.path.join(a.data, "all.jsonl"))
    train = [e for e in data if e["split"] == "train"]
    test = [e for e in data if e["split"] == "test"]
    rep: dict = {"n": len(data), "n_train": len(train), "n_test": len(test)}
    fails = []

    # 1. distribution
    t = targets()
    lab = Counter(e["gold"]["label"] for e in data)
    cat = Counter(e["category"] for e in data)
    dist = {}
    for k, share in t.items():
        have = (lab[k] if k in lab or k in ("yes", "no", "invalid") else cat[k]) / len(data)
        dist[k] = {"target": round(share, 4), "actual": round(have, 4), "ok": abs(have - share) <= a.dist_tol}
        if not dist[k]["ok"]:
            fails.append(f"distribution {k}")
    rep["distribution"] = dist
    rep["test_share"] = round(len(test) / len(data), 4)
    rep["test_share_by_category"] = {c: round(sum(e["split"] == "test" for e in data if e["category"] == c) / n, 3)
                                     for c, n in sorted(cat.items())}

    # 2. leakage
    tr_text = {e["input_text"].strip().lower() for e in train}
    exact = [e["id"] for e in test if e["input_text"].strip().lower() in tr_text]
    both = {e["group_id"] for e in train} & {e["group_id"] for e in test}
    held_in_train = sum(any(is_heldout(t_) for t_ in e.get("template_ids", [])) for e in train)
    near = near_duplicates(train, test)
    rep["leakage"] = {"exact_duplicates": len(exact), "groups_in_both_splits": len(both),
                      "heldout_templates_in_train": held_in_train,
                      "near_duplicates": len(near), "near_duplicate_rate": round(len(near) / len(test), 4),
                      "near_duplicate_examples": near[:20],
                      "test_with_heldout_template": round(sum(any(is_heldout(t_) for t_ in e.get("template_ids", []))
                                                              for e in test) / len(test), 3)}
    if exact or both or held_in_train or len(near) / len(test) >= 0.01:
        fails.append("leakage")

    # 3. invariants
    inv = invariants(data)
    rep["invariants"] = inv
    if inv:
        fails.append("invariants: " + ", ".join(inv))

    # 4. review sheet
    rep["review_sheet_rows"] = review_sheet(data, a.review_n, a.out)
    rep["hard_criteria_failed"] = fails
    write_json(os.path.join(a.out, "audit_report.json"), rep)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("distribution",)}, indent=1)[:3000])
    print("FAILED:" if fails else "ALL AUTOMATIC CRITERIA PASSED", fails)
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
