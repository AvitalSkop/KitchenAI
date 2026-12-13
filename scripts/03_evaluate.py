"""Stage 3 - score saved predictions with the rule-based verifier (+ optional LLM judge).

Usage:
  python scripts/03_evaluate.py --run outputs/baseline
  python scripts/03_evaluate.py --run outputs/sft --judge_model google/gemma-3-12b-it --judge_n 300

Writes into the run directory:
  per_example.jsonl  verifier checks for every test example (for error analysis)
  metrics.json       aggregate metrics
"""
import argparse
import json
import os
import random

import _common  # noqa: F401
from _common import read_jsonl, write_json, write_jsonl
from kitchen_ai.metrics import HEADLINE_KEYS, aggregate
from kitchen_ai.verifier import verify


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory containing predictions.jsonl")
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--bertscore", action="store_true", help="also compute BERTScore (pip install bert-score)")
    ap.add_argument("--judge_model", default=None, help="e.g. google/gemma-3-12b-it (optional)")
    ap.add_argument("--judge_n", type=int, default=300, help="number of valid-input examples to judge")
    ap.add_argument("--judge_backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--judge_tensor_parallel", type=int, default=1)
    ap.add_argument("--judge_4bit", action="store_true", help="HF backend: load the judge in 4-bit")
    ap.add_argument("--judge_dtype", default="bfloat16", choices=["bfloat16", "float16"])
    a = ap.parse_args()

    by_id = {e["id"]: e for e in read_jsonl(a.data)}
    preds = read_jsonl(os.path.join(a.run, "predictions.jsonl"))
    exs = [by_id[p["id"]] for p in preds]
    outs = [p["output"] for p in preds]
    verifs = [verify(e, o) for e, o in zip(exs, outs)]
    m = aggregate(exs, outs, verifs, bertscore=a.bertscore)

    # save the verifier results first, so a failure in the (optional) judge does not lose them
    write_json(os.path.join(a.run, "metrics_verifier.json"), m)

    if a.judge_model:
        # Triton attention needs no nvcc (FlashInfer, which vLLM may pick for Gemma-3, JIT-compiles with nvcc)
        os.environ.setdefault("KITCHEN_ATTENTION_BACKEND", "TRITON_ATTN")
        from kitchen_ai.inference import generate
        from kitchen_ai.judge import build_judge_messages, parse_judge, summarize_judgements
        idx = [i for i, (e, v) in enumerate(zip(exs, verifs)) if e["input_valid"] and v["pred_label"] in ("yes", "no")]
        random.Random(0).shuffle(idx)
        idx = sorted(idx[: a.judge_n])
        raw = generate(a.judge_model, [build_judge_messages(exs[i], outs[i]) for i in idx],
                       backend=a.judge_backend, max_new_tokens=256, tensor_parallel=a.judge_tensor_parallel,
                       load_in_4bit=a.judge_4bit, max_model_len=6144,
                       dtype=a.judge_dtype)
        js = [parse_judge(t) for t in raw]
        for i, j in zip(idx, js):
            verifs[i]["judge"] = j
        m.update(summarize_judgements(js))

    write_jsonl(os.path.join(a.run, "per_example.jsonl"),
                [{"id": e["id"], "category": e["category"], **v} for e, v in zip(exs, verifs)])
    write_json(os.path.join(a.run, "metrics.json"), m)
    print(json.dumps({k: m.get(k) for k in HEADLINE_KEYS + ["judge_recipe_quality", "judge_explanation_quality"]
                      if k in m}, indent=1))
    print("confusion matrix (rows = gold):", json.dumps(m["confusion_matrix"], indent=1))


if __name__ == "__main__":
    main()
