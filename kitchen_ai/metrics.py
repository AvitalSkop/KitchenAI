"""Aggregate metrics over a test set + statistics for the before/after comparison.

All metrics are standard and well known:
  * Format adherence: strict JSON rate, schema-compliance rate
  * Classification (3 classes: invalid / yes / no): accuracy, macro-F1, confusion matrix
  * Invalid-input detection (binary): precision / recall / F1
  * Decision on valid inputs (binary yes/no): precision / recall / F1, false-yes & false-no rates
  * Grounding / faithfulness: ingredient precision, hallucination rate, quantity compliance,
    constraint-satisfaction rate (rule-checked)
  * Text overlap with the gold recipe: ROUGE-L (F1) and, optionally, BERTScore
  * Headline: Task Success Rate, with a 95% bootstrap confidence interval
  * Paired comparison of two models: exact McNemar test on task success
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict

LABELS = ["invalid", "yes", "no"]


def _safe_div(a, b):
    return a / b if b else 0.0


def prf(tp: int, fp: int, fn: int) -> dict:
    p, r = _safe_div(tp, tp + fp), _safe_div(tp, tp + fn)
    return {"precision": p, "recall": r, "f1": _safe_div(2 * p * r, p + r)}


def rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L F1 on lower-cased word tokens (LCS based, Lin 2004)."""
    a, b = pred.lower().split(), ref.lower().split()
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    p, r = lcs / len(a), lcs / len(b)
    return _safe_div(2 * p * r, p + r)


def recipe_text(o: dict | None) -> str:
    if not isinstance(o, dict) or not isinstance(o.get("recipe"), dict):
        return ""
    rec = o["recipe"]
    ings = " ".join(f"{x.get('quantity')} {x.get('unit')} {x.get('name')}" for x in rec.get("ingredients", [])
                    if isinstance(x, dict))
    steps = " ".join(s for s in rec.get("steps", []) if isinstance(s, str))
    return f"{rec.get('title', '')} {ings} {steps}"


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Exact (binomial) McNemar test on paired binary outcomes a (model A) vs b (model B)."""
    b01 = sum(1 for x, y in zip(a, b) if not x and y)   # A wrong, B right
    b10 = sum(1 for x, y in zip(a, b) if x and not y)   # A right, B wrong
    n = b01 + b10
    if n == 0:
        return {"b01": 0, "b10": 0, "p_value": 1.0}
    k = min(b01, b10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"b01": b01, "b10": b10, "p_value": min(1.0, 2 * p)}


def aggregate(examples: list[dict], outputs: list[str], verifs: list[dict],
              bertscore: bool = False) -> dict:
    n = len(examples)
    m: dict = {"n": n}
    m["strict_json_rate"] = sum(v["strict_json"] for v in verifs) / n
    m["parse_rate"] = sum(v["parsed"] for v in verifs) / n
    m["schema_valid_rate"] = sum(v["schema_valid"] for v in verifs) / n

    # ---- 3-class classification ----
    gold = [e["gold"]["label"] for e in examples]
    pred = [v["pred_label"] if v["pred_label"] in LABELS else "other" for v in verifs]
    cm = {g: Counter() for g in LABELS}
    for g, p in zip(gold, pred):
        cm[g][p] += 1
    m["confusion_matrix"] = {g: {p: cm[g][p] for p in LABELS + ["other"]} for g in LABELS}
    m["accuracy"] = sum(g == p for g, p in zip(gold, pred)) / n
    per_class = {}
    for c in LABELS:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        per_class[c] = prf(tp, fp, fn)
    m["per_class"] = per_class
    m["macro_f1"] = sum(per_class[c]["f1"] for c in LABELS) / len(LABELS)
    m["invalid_detection"] = per_class["invalid"]

    # ---- yes/no decision on valid inputs ----
    idx = [i for i, e in enumerate(examples) if e["input_valid"]]
    gy = [gold[i] for i in idx]
    py = [pred[i] for i in idx]
    m["decision_yes"] = prf(sum(g == "yes" and p == "yes" for g, p in zip(gy, py)),
                            sum(g == "no" and p == "yes" for g, p in zip(gy, py)),
                            sum(g == "yes" and p != "yes" for g, p in zip(gy, py)))
    n_no, n_yes = gy.count("no"), gy.count("yes")
    m["false_yes_rate"] = _safe_div(sum(g == "no" and p == "yes" for g, p in zip(gy, py)), n_no)
    m["false_no_rate"] = _safe_div(sum(g == "yes" and p == "no" for g, p in zip(gy, py)), n_yes)
    rt = [verifs[i]["request_type_correct"] for i in idx if verifs[i]["request_type_correct"] is not None]
    m["request_type_accuracy"] = _safe_div(sum(rt), len(rt))

    # ---- grounding (over every output that contains a recipe) ----
    rec_v = [v for v in verifs if v["pred_label"] == "yes" and v["ingredient_precision"] is not None]
    m["n_recipes"] = len(rec_v)
    m["ingredient_precision"] = _safe_div(sum(v["ingredient_precision"] for v in rec_v), len(rec_v))
    m["hallucination_rate"] = _safe_div(sum(v["n_hallucinated"] > 0 for v in rec_v), len(rec_v))
    m["quantity_compliance_rate"] = _safe_div(sum(bool(v["quantities_ok"]) for v in rec_v), len(rec_v))
    m["constraint_satisfaction_rate"] = _safe_div(sum(bool(v["constraints_ok"]) for v in rec_v), len(rec_v))
    m["recipe_complete_rate"] = _safe_div(sum(bool(v.get("recipe_complete")) for v in rec_v), len(rec_v))
    m["unlisted_in_steps_rate"] = _safe_div(sum(bool(v.get("unlisted_in_steps")) for v in rec_v), len(rec_v))
    # the same grounding numbers restricted to gold-YES examples (comparable across models)
    gy_v = [v for e, v in zip(examples, verifs) if e["gold"]["label"] == "yes" and v in rec_v]
    m["hallucination_rate_gold_yes"] = _safe_div(sum(v["n_hallucinated"] > 0 for v in gy_v), len(gy_v))
    m["preference_satisfaction"] = preference_satisfaction(examples, outputs, verifs)
    dm = [v["dish_match"] for v in rec_v if v["dish_match"] is not None]
    m["dish_match_rate"] = _safe_div(sum(dm), len(dm))
    br = [v["blocker_recall"] for v in verifs if v["blocker_recall"] is not None]
    m["blocker_recall"] = _safe_div(sum(br), len(br))

    # ---- text overlap with the gold recipe (specific requests, both yes) ----
    from .verifier import parse_output
    pairs = []
    for e, o, v in zip(examples, outputs, verifs):
        if e["gold"]["label"] == "yes" and e["request_type"] == "specific" and v["pred_label"] == "yes":
            po, _ = parse_output(o)
            pairs.append((recipe_text(po), recipe_text(json.loads(e["gold_output"]))))
    m["rouge_l"] = _safe_div(sum(rouge_l(p, r) for p, r in pairs), len(pairs))
    if bertscore and pairs:
        try:
            from bert_score import score
            _, _, f1 = score([p for p, _ in pairs], [r for _, r in pairs], lang="en", verbose=False)
            m["bertscore_f1"] = float(f1.mean())
        except ImportError:
            m["bertscore_f1"] = None

    # ---- headline ----
    ts = [float(v["task_success"]) for v in verifs]
    m["task_success_rate"] = sum(ts) / n
    m["task_success_ci95"] = bootstrap_ci(ts)
    by_cat = defaultdict(list)
    for e, v in zip(examples, verifs):
        by_cat[e["category"]].append(v["task_success"])
    m["task_success_by_category"] = {c: sum(x) / len(x) for c, x in sorted(by_cat.items())}
    by_tag = defaultdict(list)
    from .phrasing import is_heldout
    for e, v in zip(examples, verifs):
        tags = set(e.get("tags", []))
        tags.add("heldout_template" if any(is_heldout(t) for t in e.get("template_ids", [])) else "seen_templates")
        if e.get("profile"):
            tags.add("has_profile")
        for t in tags:
            by_tag[t].append(v["task_success"])
    m["task_success_by_tag"] = {t: {"n": len(x), "rate": sum(x) / len(x)} for t, x in sorted(by_tag.items())}
    return m


def preference_satisfaction(examples, outputs, verifs) -> float | None:
    """Among correct-YES answers for users with DISLIKES, the share whose recipe avoids every disliked
    ingredient whenever the gold answer managed to avoid it (soft constraint, not part of task success)."""
    from .verifier import _resolve, parse_output
    hits = []
    for e, o, v in zip(examples, outputs, verifs):
        dis = set((e.get("constraints") or {}).get("dislikes") or [])
        if not dis or e["gold"]["label"] != "yes" or v["pred_label"] != "yes":
            continue
        gold_used = {u["item"] for u in e["gold"]["plan"]["used"]}
        avoidable = dis - gold_used
        if not avoidable:
            continue
        po, _ = parse_output(o)
        used = set()
        for x in (po or {}).get("recipe", {}).get("ingredients", []) if isinstance((po or {}).get("recipe"), dict) else []:
            if isinstance(x, dict) and isinstance(x.get("name"), str):
                c, _ = _resolve(x["name"], e["pantry"], e["pantry_names"])
                used.add(c)
        hits.append(not (used & avoidable))
    return _safe_div(sum(hits), len(hits)) if hits else None


HEADLINE_KEYS = ["task_success_rate", "strict_json_rate", "schema_valid_rate", "accuracy", "macro_f1",
                 "false_yes_rate", "false_no_rate", "request_type_accuracy", "ingredient_precision",
                 "hallucination_rate", "quantity_compliance_rate", "constraint_satisfaction_rate",
                 "recipe_complete_rate", "dish_match_rate", "blocker_recall", "preference_satisfaction", "rouge_l"]
