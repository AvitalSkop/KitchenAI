"""Stage 1 - build the synthetic dataset and the 70/30 split.

Outputs (in --out, default data/):
  all.jsonl        every example with metadata, gold output and negative outputs
  train.jsonl      ~70% (split per GROUP at generation time, stratified by category: paraphrases and
                   counterfactual profile pairs never straddle train and test)
  test.jsonl       ~30% (about half of its examples use held-out phrasing templates never seen in train)
  sft_train.jsonl  prompt/completion pairs for LoRA-SFT (gold outputs only)
  sft_val.jsonl    small held-out part of train for monitoring eval loss
  dpo_train.jsonl  prompt/chosen/rejected triples (gold vs each negative), for optional DPO
  stats.json       counts per category / label / negative type
  samples.md       a few human-readable examples (good for the report / slides)

Usage: python scripts/01_build_dataset.py --n 7000
"""
import argparse
import json
import os
import random

import _common  # noqa: F401  (sets sys.path)
from _common import write_json, write_jsonl
from kitchen_ai.data_gen import generate_dataset, split_dataset, summarize
from kitchen_ai.prompts import build_messages


def sft_row(ex):
    return {"id": ex["id"], "prompt": build_messages(ex["input_text"]),
            "completion": [{"role": "assistant", "content": ex["gold_output"]}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=7000, help="number of INPUTS to generate (60/28/12 yes/no/invalid)")
    ap.add_argument("--negatives", type=int, default=4, help="negative outputs per input")
    ap.add_argument("--test_frac", type=float, default=0.3)
    ap.add_argument("--val_frac", type=float, default=0.05, help="share of TRAIN kept for eval loss")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    data = generate_dataset(a.n, a.negatives, a.seed, a.test_frac)
    train, test = split_dataset(data)
    rng = random.Random(a.seed)
    groups = sorted({e["group_id"] for e in train})
    rng.shuffle(groups)
    val_groups = set(groups[: int(len(groups) * a.val_frac)])  # validation is split by group as well
    val = [e for e in train if e["group_id"] in val_groups]
    tr = [e for e in train if e["group_id"] not in val_groups]
    rng.shuffle(tr)

    write_jsonl(os.path.join(a.out, "all.jsonl"), data)
    write_jsonl(os.path.join(a.out, "train.jsonl"), train)
    write_jsonl(os.path.join(a.out, "test.jsonl"), test)
    write_jsonl(os.path.join(a.out, "sft_train.jsonl"), [sft_row(e) for e in tr])
    write_jsonl(os.path.join(a.out, "sft_val.jsonl"), [sft_row(e) for e in val])
    write_jsonl(os.path.join(a.out, "dpo_train.jsonl"), [
        {"id": e["id"], "error_type": n["error_type"], "prompt": build_messages(e["input_text"]),
         "chosen": [{"role": "assistant", "content": e["gold_output"]}],
         "rejected": [{"role": "assistant", "content": n["output"]}]}
        for e in tr for n in e["negatives"]])
    stats = {"all": summarize(data), "train": summarize(train), "test": summarize(test),
             "sft_train": len(tr), "sft_val": len(val)}
    write_json(os.path.join(a.out, "stats.json"), stats)

    with open(os.path.join(a.out, "samples.md"), "w", encoding="utf-8") as f:
        seen = set()
        for e in data:
            if e["category"] in seen:
                continue
            seen.add(e["category"])
            f.write(f"## {e['category']}\n\n**Input**\n```\n{e['input_text']}\n```\n**Gold output**\n```json\n"
                    f"{json.dumps(json.loads(e['gold_output']), indent=2)}\n```\n")
            for n in e["negatives"]:
                f.write(f"**Negative ({n['error_type']})**\n```\n{n['output'][:600]}\n```\n")
            f.write("\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "all"} | {"all_n": len(data)}, indent=1)[:2000])
    print(f"wrote dataset to {a.out}/")


if __name__ == "__main__":
    main()
