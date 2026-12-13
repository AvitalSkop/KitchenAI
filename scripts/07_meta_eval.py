"""Meta-evaluation: is our EVALUATION itself trustworthy?

1. Verifier sanity: every gold output must pass, and every synthetic negative output must
   be rejected. We report the detection rate per error type. (This is the second use of the
   invalid outputs in the dataset.)
2. (optional, --judge_model) Judge reliability: on N examples the judge scores the gold
   output and one negative; we report how often gold gets the higher score (pairwise
   accuracy) - a judge that can't tell them apart should not be trusted.

Usage: python scripts/07_meta_eval.py [--judge_model google/gemma-3-12b-it --judge_n 200]
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict

import _common  # noqa: F401
from _common import read_jsonl, write_json
from kitchen_ai.verifier import verify


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--out", default="outputs/meta_eval.json")
    ap.add_argument("--judge_model", default=None)
    ap.add_argument("--judge_n", type=int, default=200)
    ap.add_argument("--judge_backend", choices=["vllm", "hf"], default="vllm")
    a = ap.parse_args()
    data = read_jsonl(a.data)

    gold_pass = sum(verify(e, e["gold_output"])["task_success"] for e in data)
    det = defaultdict(Counter)
    for e in data:
        for n in e["negatives"]:
            det[n["error_type"]][not verify(e, n["output"])["task_success"]] += 1
    res = {"gold_pass_rate": gold_pass / len(data),
           "negative_detection_rate": {k: v[True] / (v[True] + v[False]) for k, v in sorted(det.items())},
           "negative_detection_overall": sum(v[True] for v in det.values()) / sum(sum(v.values()) for v in det.values())}

    if a.judge_model:
        from kitchen_ai.inference import generate
        from kitchen_ai.judge import build_judge_messages, parse_judge
        rng = random.Random(0)
        valid = [e for e in data if e["input_valid"]]
        sample = rng.sample(valid, min(a.judge_n, len(valid)))
        pairs = [(e, e["gold_output"], rng.choice(e["negatives"])) for e in sample]
        convs = []
        for e, g, n in pairs:
            convs += [build_judge_messages(e, g), build_judge_messages(e, n["output"])]
        raw = generate(a.judge_model, convs, backend=a.judge_backend, max_new_tokens=256, max_model_len=6144)
        wins = Counter()
        for k, (e, g, n) in enumerate(pairs):
            jg, jn = parse_judge(raw[2 * k]), parse_judge(raw[2 * k + 1])
            if not jg or not jn:
                wins["unparsed"] += 1
                continue
            sg, sn = jg["explanation_quality"] + (jg["recipe_quality"] or 0), jn["explanation_quality"] + (jn["recipe_quality"] or 0)
            wins["gold_better" if sg > sn else "tie" if sg == sn else "negative_better"] += 1
        res["judge_pairwise"] = dict(wins)
        res["judge_pairwise_accuracy"] = wins["gold_better"] / max(1, len(pairs) - wins["unparsed"])

    write_json(a.out, res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
