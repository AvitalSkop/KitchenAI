"""Smoke test of the WHOLE pipeline on a GPU machine, in ~10-20 minutes, before the real run.

Runs every stage with tiny settings and checks that each one produces its files:
  dataset (200 inputs) -> meta-eval -> audit -> baseline generation (20 test examples) -> evaluation
  -> LoRA SFT (20 steps) -> generation with the adapter -> evaluation -> compare -> DPO (10 steps)
Numbers from the smoke test mean nothing; it only proves the environment (CUDA, vLLM, TRL, PEFT
versions, VRAM) works. Pass the same memory flags you plan to use for the real run.

Usage:
  python scripts/00_smoke_test.py                       # vLLM, bf16
  python scripts/00_smoke_test.py --backend hf --fp16 --qlora   # older / smaller GPUs
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(name, args, must_exist):
    t = time.time()
    print(f"\n=== {name}: {' '.join(args)}", flush=True)
    r = subprocess.run([sys.executable] + args, cwd=ROOT)
    ok = r.returncode == 0 and all(os.path.exists(os.path.join(ROOT, p)) for p in must_exist)
    print(f"=== {name}: {'OK' if ok else 'FAILED'} ({time.time() - t:.0f}s)", flush=True)
    if not ok:
        sys.exit(f"smoke test failed at stage '{name}'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--skip_dpo", action="store_true")
    ap.add_argument("--gpu_memory_utilization", default=None, help="vLLM: fraction of TOTAL memory (shared GPUs)")
    ap.add_argument("--dir", default="smoke")
    a = ap.parse_args()
    d = a.dir
    shutil.rmtree(os.path.join(ROOT, d), ignore_errors=True)
    dt = ["--dtype", "float16"] if a.fp16 else []
    mem = (["--fp16"] if a.fp16 else []) + (["--qlora"] if a.qlora else [])
    gen = ["--backend", a.backend, "--limit", "20", "--max_new_tokens", "512"] + dt + (
        ["--load_in_4bit"] if a.qlora and a.backend == "hf" else []) + (
        ["--gpu_memory_utilization", a.gpu_memory_utilization] if a.gpu_memory_utilization else [])


    run("dataset", ["scripts/01_build_dataset.py", "--n", "200", "--out", f"{d}/data"], [f"{d}/data/sft_train.jsonl"])
    run("meta-eval", ["scripts/07_meta_eval.py", "--data", f"{d}/data/test.jsonl", "--out", f"{d}/meta.json"],
        [f"{d}/meta.json"])
    run("audit", ["scripts/08_audit_dataset.py", "--data", f"{d}/data", "--out", f"{d}/audit", "--review_n", "30",
                   "--dist_tol", "0.06"],  # 200 examples: paraphrase / counterfactual siblings shift shares a few points
        [f"{d}/audit/audit_report.json"])
    run("baseline generation", ["scripts/02_generate.py", "--model", a.model, "--data", f"{d}/data/test.jsonl",
                                "--out", f"{d}/baseline"] + gen, [f"{d}/baseline/predictions.jsonl"])
    run("baseline evaluation", ["scripts/03_evaluate.py", "--run", f"{d}/baseline", "--data", f"{d}/data/test.jsonl"],
        [f"{d}/baseline/metrics.json"])
    run("LoRA SFT", ["scripts/04_train_lora.py", "--model", a.model, "--train", f"{d}/data/sft_train.jsonl",
                     "--val", f"{d}/data/sft_val.jsonl", "--out", f"{d}/ckpt_sft", "--max_steps", "20",
                     "--eval_steps", "10", "--batch_size", "2", "--grad_accum", "2"] + mem,
        [f"{d}/ckpt_sft/adapter_config.json"])
    run("SFT generation", ["scripts/02_generate.py", "--model", a.model, "--adapter", f"{d}/ckpt_sft",
                           "--data", f"{d}/data/test.jsonl", "--out", f"{d}/sft"] + gen, [f"{d}/sft/predictions.jsonl"])
    run("SFT evaluation", ["scripts/03_evaluate.py", "--run", f"{d}/sft", "--data", f"{d}/data/test.jsonl"],
        [f"{d}/sft/metrics.json"])
    run("compare", ["scripts/06_compare.py", "--runs", f"baseline={d}/baseline", f"sft={d}/sft", "--out", f"{d}/compare"],
        [f"{d}/compare"])
    if not a.skip_dpo:
        run("DPO", ["scripts/05_train_dpo.py", "--model", a.model, "--sft_adapter", f"{d}/ckpt_sft",
                    "--data", f"{d}/data/dpo_train.jsonl", "--out", f"{d}/ckpt_dpo", "--max_steps", "10",
                    "--batch_size", "1", "--grad_accum", "2", "--max_pairs", "40"] + mem,
            [f"{d}/ckpt_dpo/adapter_config.json"])
    print(f"\nSMOKE TEST PASSED - the environment can run the full pipeline. (outputs in {d}/, safe to delete)")


if __name__ == "__main__":
    main()
