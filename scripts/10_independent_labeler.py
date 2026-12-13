"""Phase 4 - independent second opinion on the gold labels (GPU).

A strong LLM that did NOT produce the data reads each sampled input together with the gold answer
and answers: is the decision (invalid / yes / no) right, and is the reason right? It does not see
our KB; it uses common cooking knowledge. Every disagreement is written to a sheet for MANUAL review:
a disagreement is either a dataset error (fix the generator / KB) or a labeler error (note it).

This is not a metric of the dataset by itself - LLM labelers make mistakes - but it is a cheap way to
point human reviewers at the examples most likely to be wrong.

Usage:
  python scripts/10_independent_labeler.py --data data/all.jsonl --n 600 \
      --model Qwen/Qwen3-30B-A3B-Instruct-2507        # or google/gemma-3-27b-it / gemma-3-12b-it
Outputs: outputs/labeler/agreement.json, outputs/labeler/disagreements.md
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict

import _common  # noqa: F401
from _common import read_jsonl, write_json
from kitchen_ai.verifier import parse_output

SYSTEM = """You are checking the answers of a cooking assistant for correctness.
The assistant receives an English message with the user's ingredients (with quantities), an optional dish request,
constraints and sometimes a user profile. It must answer:
  - "invalid_input" if the message is off-topic, lists no ingredients, has an ingredient without a quantity,
    a negative or absurd quantity, non-food items, asks for a non-food "dish", is not in English, or is gibberish;
  - otherwise can_cook "yes" with a recipe, or "no" with the reason.
Rules the assistant follows: water, salt and black pepper are always available; nothing else may be used unless
listed; quantities may not exceed what the user has; diet and allergy constraints (also in a profile) are hard;
dislikes are soft; a time limit applies to the TOTAL time including soaking/chilling/rising; common
substitutions (another oil, another milk, lime for lemon...) are allowed; garnishes and other optional
ingredients may be left out; a quantity of 0 means the user doesn't have it.

Reply with ONLY a JSON object:
{"decision_correct": true/false, "reason_correct": true/false, "your_decision": "invalid"|"yes"|"no", "comment": "<one sentence>"}"""


def messages(ex):
    user = f"### User message\n{ex['input_text']}\n\n### Assistant answer\n{ex['gold_output']}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def stratified(data, n, seed):
    rng = random.Random(seed)
    by = defaultdict(list)
    for e in data:
        by[e["category"]].append(e)
    out = []
    for c, xs in sorted(by.items()):
        rng.shuffle(xs)
        out += xs[: max(5, round(n * len(xs) / len(data)))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/all.jsonl")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--tensor_parallel", type=int, default=1)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--out", default="outputs/labeler")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from kitchen_ai.inference import generate

    sample = stratified(read_jsonl(a.data), a.n, a.seed)
    raw = generate(a.model, [messages(e) for e in sample], backend=a.backend, max_new_tokens=300,
                   tensor_parallel=a.tensor_parallel, load_in_4bit=a.load_in_4bit, max_model_len=6144)
    agree, by_cat, dis, unparsed = Counter(), defaultdict(Counter), [], 0
    for e, t in zip(sample, raw):
        o, _ = parse_output(t)
        if not o or not isinstance(o.get("decision_correct"), bool):
            unparsed += 1
            continue
        ok = o["decision_correct"] and o.get("reason_correct") is not False
        agree[ok] += 1
        by_cat[e["category"]][ok] += 1
        if not ok:
            dis.append((e, o))
    res = {"n": len(sample), "unparsed": unparsed, "agreement": agree[True] / max(1, sum(agree.values())),
           "agreement_by_category": {c: v[True] / sum(v.values()) for c, v in sorted(by_cat.items())},
           "n_disagreements": len(dis)}
    os.makedirs(a.out, exist_ok=True)
    write_json(os.path.join(a.out, "agreement.json"), res)
    with open(os.path.join(a.out, "disagreements.md"), "w", encoding="utf-8") as f:
        f.write("# Disagreements to review by hand\n\nVerdict per row: dataset error / labeler error.\n\n")
        for e, o in dis:
            f.write(f"## {e['id']} ({e['category']})\n\n```\n{e['input_text']}\n```\n**Gold:** `{e['gold_output'][:800]}`\n\n"
                    f"**Labeler:** {json.dumps(o, ensure_ascii=False)}\n\nVerdict: \n\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
