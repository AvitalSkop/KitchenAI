"""Stage 6 - compare evaluated runs (e.g. baseline vs SFT vs DPO).

Usage: python scripts/06_compare.py --runs baseline=outputs/baseline sft=outputs/sft [dpo=outputs/dpo]

Writes outputs/comparison.md (metric table, per-category table, McNemar test vs the first
run) and outputs/comparison.png (bar chart) if matplotlib is installed.
"""
import argparse
import json
import os

import _common  # noqa: F401
from _common import read_jsonl
from kitchen_ai.metrics import HEADLINE_KEYS, mcnemar_exact

LOWER_IS_BETTER = {"false_yes_rate", "false_no_rate", "hallucination_rate"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=run_dir pairs; the first is the reference")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    runs = [r.split("=", 1) for r in a.runs]
    M = {n: json.load(open(os.path.join(d, "metrics.json"))) for n, d in runs}
    P = {n: {x["id"]: x for x in read_jsonl(os.path.join(d, "per_example.jsonl"))} for n, d in runs}
    names = [n for n, _ in runs]
    ref = names[0]

    keys = HEADLINE_KEYS + [k for k in ("judge_recipe_quality", "judge_explanation_quality",
                                        "judge_soft_constraints_ok", "bertscore_f1") if k in M[ref]]
    lines = ["# Kitchen AI - model comparison", "", "| metric | " + " | ".join(names) + " |",
             "|---|" + "---|" * len(names)]
    for k in keys:
        cells = []
        for n in names:
            v = M[n].get(k)
            if v is None:
                cells.append("-")
                continue
            s = f"{v:.3f}"
            if n != ref and M[ref].get(k) is not None:
                d = v - M[ref][k]
                s += f" ({'+' if d >= 0 else ''}{d:.3f})"
            cells.append(s)
        arrow = " (lower is better)" if k in LOWER_IS_BETTER else ""
        lines.append(f"| {k}{arrow} | " + " | ".join(cells) + " |")
    lines += ["", "95% bootstrap CI of task success: " +
              ", ".join(f"{n}: [{M[n]['task_success_ci95'][0]:.3f}, {M[n]['task_success_ci95'][1]:.3f}]"
                        for n in names), ""]
    lines += ["## Task success by input category", "", "| category | " + " | ".join(names) + " |",
              "|---|" + "---|" * len(names)]
    for c in M[ref]["task_success_by_category"]:
        lines.append(f"| {c} | " + " | ".join(f"{M[n]['task_success_by_category'].get(c, 0):.3f}" for n in names) + " |")
    if all("task_success_by_tag" in M[n] for n in names):
        lines += ["", "## Task success on hard cases and unseen phrasing", "",
                  "| tag | n | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
        for t, v in M[ref]["task_success_by_tag"].items():
            lines.append(f"| {t} | {v['n']} | " + " | ".join(
                f"{M[n]['task_success_by_tag'].get(t, {}).get('rate', 0):.3f}" for n in names) + " |")
    lines += ["", "## Paired significance (exact McNemar on task success, vs " + ref + ")", ""]

    for n in names[1:]:
        ids = sorted(set(P[ref]) & set(P[n]))
        t = mcnemar_exact([P[ref][i]["task_success"] for i in ids], [P[n][i]["task_success"] for i in ids])
        lines.append(f"- {n}: fixed {t['b01']} examples, broke {t['b10']}, p = {t['p_value']:.2e}")
    for n in names:
        lines += ["", f"## Confusion matrix - {n} (rows = gold, cols = predicted)", "",
                  "| gold \\ pred | invalid | yes | no | other |", "|---|---|---|---|---|"]
        for g, row in M[n]["confusion_matrix"].items():
            lines.append(f"| {g} | " + " | ".join(str(row[p]) for p in ("invalid", "yes", "no", "other")) + " |")
    os.makedirs(a.out, exist_ok=True)
    md = "\n".join(lines) + "\n"
    open(os.path.join(a.out, "comparison.md"), "w").write(md)
    print(md)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plot_keys = ["task_success_rate", "strict_json_rate", "accuracy", "macro_f1", "ingredient_precision",
                     "constraint_satisfaction_rate"]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        w = 0.8 / len(names)
        for j, n in enumerate(names):
            ax.bar([i + j * w for i in range(len(plot_keys))], [M[n].get(k) or 0 for k in plot_keys], w, label=n)
        ax.set_xticks([i + w * (len(names) - 1) / 2 for i in range(len(plot_keys))])
        ax.set_xticklabels([k.replace("_", "\n") for k in plot_keys], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.set_title("Kitchen AI - before vs after fine-tuning")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "comparison.png"), dpi=150)
        print("saved", os.path.join(a.out, "comparison.png"))
    except ImportError:
        pass


if __name__ == "__main__":
    main()
