"""Look at the GPUs you are allowed to use and print the settings for every stage.

It reads name / total / FREE memory / compute capability with nvidia-smi (FREE matters: on a shared
server other jobs may already hold part of a card), picks a memory profile, and prints:
  * a table of the GPUs,
  * the flags for training, generation and the judge,
  * the exact commands to run.
With --emit-env it prints shell variables instead (used by run_all.sh).

Usage:
  python scripts/check_gpus.py                 # all visible GPUs
  python scripts/check_gpus.py --gpus 2,3      # only GPUs 2 and 3
  python scripts/check_gpus.py --gpus 0 --profile 16   # force a profile (GB per GPU)
"""
import argparse
import os
import shlex
import subprocess
import sys

EFFECTIVE_BATCH = 16  # batch_size x grad_accum x num_train_gpus, kept constant so results are comparable

# per-GPU FREE memory (GB) -> settings. Measured needs of Qwen3-4B (bf16 weights ~8 GB):
#   LoRA bf16 + gradient checkpointing, 3k-token sequences: ~14 GB at batch 1, +~2.5 GB per extra sequence
#   QLoRA (4-bit base): ~6 GB at batch 1 ; vLLM inference: weights 8 GB + KV cache (>= 4 GB is plenty)
PROFILES = [  # (min free GB, name, per-device batch, train extra flags, generation flags)
    (70, "80", 8, [], []),
    (36, "40", 4, [], []),
    (20, "24", 2, [], []),
    (14, "16", 2, ["--qlora"], ["--max_model_len", "3072"]),
    (9, "12", 1, ["--qlora", "--max_length", "2560"], ["--backend", "hf", "--load_in_4bit", "--batch_size", "8"]),
]


def query():
    fields = "index,name,memory.total,memory.free,compute_cap"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        try:  # older drivers have no compute_cap field
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
        except (FileNotFoundError, subprocess.CalledProcessError):
            sys.exit("nvidia-smi not found: no NVIDIA GPU / driver visible on this machine")
    gpus = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        cc = float(p[4]) if len(p) > 4 and p[4] not in ("", "[N/A]") else None
        gpus.append({"index": int(p[0]), "name": p[1], "total_gb": float(p[2]) / 1024, "free_gb": float(p[3]) / 1024,
                     "cc": cc})
    return gpus


def bf16_ok(g):
    if g["cc"] is not None:
        return g["cc"] >= 8.0
    return not any(k in g["name"] for k in ("V100", "T4", "P100", "RTX 20", "TITAN V", "Quadro RTX"))


def pick(free, force_profile=None):
    for p in PROFILES:
        if (force_profile and p[1] == str(force_profile)) or (not force_profile and free >= p[0]):
            return p
    return None


def plan(gpus, force_profile=None):
    n = len(gpus)
    # 1 GPU: everything on it, one after the other. 2+ GPUs: the GPU with the most free memory generates
    # (the baseline runs WHILE the others train) and the rest train with DDP.
    order = sorted(gpus, key=lambda g: -g["free_gb"])
    gen_g = order[0]
    train_g = order[1:] if n >= 2 else [gen_g]
    tfree = min(g["free_gb"] for g in train_g)
    tprof = pick(tfree, force_profile)
    gprof = pick(gen_g["free_gb"], force_profile)
    if tprof is None or gprof is None:
        sys.exit(f"Only {min(tfree, gen_g['free_gb']):.1f} GB free per GPU: below the ~9 GB minimum "
                 f"(QLoRA, batch 1). Free a GPU first.")
    bf16_train = all(bf16_ok(g) for g in train_g)
    bf16_gen = bf16_ok(gen_g)
    nproc = len(train_g)
    bs, train_extra = tprof[2], tprof[3]
    accum = max(1, EFFECTIVE_BATCH // (bs * nproc))
    train = ["--batch_size", str(bs), "--grad_accum", str(accum)] + train_extra + ([] if bf16_train else ["--fp16"])
    # vLLM takes a FRACTION OF TOTAL memory: never ask for more than is free now (minus 1 GB of slack)
    util = round(min(0.90, max(0.3, (gen_g["free_gb"] - 1.0) / gen_g["total_gb"])), 2)
    gen = list(gprof[4])
    if "--backend" not in gen:
        gen += ["--gpu_memory_utilization", str(util)]
    if not bf16_gen:
        gen += ["--dtype", "float16"]
    free_all = min(g["free_gb"] for g in gpus)
    fp = [] if all(bf16_ok(g) for g in gpus) else ["--judge_dtype", "float16"]
    # judge (Gemma-3-12B, bf16 weights ~24 GB); it runs on the generation GPU (or 2 GPUs with tensor parallel)
    if gen_g["free_gb"] >= 32:
        judge = ["--judge_model", "google/gemma-3-12b-it"] + fp
    elif n >= 2 and free_all >= 18:
        judge = ["--judge_model", "google/gemma-3-12b-it", "--judge_tensor_parallel", "2"] + fp
    elif gen_g["free_gb"] >= 12:
        judge = ["--judge_model", "google/gemma-3-12b-it", "--judge_backend", "hf", "--judge_4bit"]
    else:
        judge = ["--judge_model", "google/gemma-3-4b-it", "--judge_backend", "hf", "--judge_4bit"]
    # optional stronger judge: JUDGE_MODEL=google/gemma-3-27b-it (bf16 ~55 GB, needs a free 80 GB GPU)
    if os.environ.get("JUDGE_MODEL"):
        judge[1] = os.environ["JUDGE_MODEL"]
    # independent labeler: Qwen3-30B-A3B (~61 GB in bf16) where it fits, otherwise Gemma-3-12B
    if gen_g["free_gb"] >= 70:
        labeler = ["--model", "Qwen/Qwen3-30B-A3B-Instruct-2507"]
    elif n >= 4 and free_all >= 20:
        labeler = ["--model", "Qwen/Qwen3-30B-A3B-Instruct-2507", "--tensor_parallel", "4"]
    elif n >= 2 and free_all >= 38:
        labeler = ["--model", "Qwen/Qwen3-30B-A3B-Instruct-2507", "--tensor_parallel", "2"]
    elif gen_g["free_gb"] >= 32:
        labeler = ["--model", "google/gemma-3-12b-it"]
    else:
        labeler = ["--model", "google/gemma-3-12b-it", "--backend", "hf", "--load_in_4bit"]
    sg = order[-1]  # the smoke test runs on the GPU with the LEAST free memory: if it works there, it works everywhere
    sp = pick(sg["free_gb"], force_profile)
    s_util = round(min(0.90, max(0.3, (sg["free_gb"] - 1.0) / sg["total_gb"])), 2)
    smoke = (["--backend", "hf"] if "hf" in sp[4] else []) + ([] if bf16_ok(sg) else ["--fp16"]) + \
            (["--qlora"] if "--qlora" in sp[3] else []) + \
            ([] if "hf" in sp[4] else ["--gpu_memory_utilization", str(s_util)])

    warn = []
    if nproc > 1 and len({g["name"] for g in train_g}) > 1:
        warn.append("training GPUs are of different types: DDP runs at the speed of the slowest one")
    return {"profile": tprof[1], "gen_profile": gprof[1], "free": tfree, "gen_gpu": gen_g["index"],
            "train_gpus": [g["index"] for g in train_g], "nproc": nproc, "train": train, "gen": gen, "judge": judge,
            "labeler": labeler, "smoke": smoke, "smoke_gpu": order[-1]["index"], "warn": warn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default=None, help="comma-separated GPU indices to use (default: all)")
    ap.add_argument("--profile", default=None, choices=[p[1] for p in PROFILES], help="force a profile (GB)")
    ap.add_argument("--emit-env", action="store_true")
    a = ap.parse_args()
    gpus = query()
    if a.gpus:
        want = [int(x) for x in a.gpus.split(",")]
        gpus = [g for g in gpus if g["index"] in want]
        if len(gpus) != len(want):
            sys.exit(f"some of GPUs {want} do not exist")
    p = plan(gpus, a.profile)
    q = lambda xs: " ".join(shlex.quote(x) for x in xs)
    if a.emit_env:
        print(f"PROFILE={p['profile']}")
        print(f"GEN_GPU={p['gen_gpu']}")
        print(f"ALL_GPUS={','.join(str(g['index']) for g in gpus)}")
        print(f"TRAIN_GPUS={','.join(map(str, p['train_gpus']))}")
        print(f"NPROC={p['nproc']}")
        for k in ("train", "gen", "judge", "labeler"):
            print(f"{k.upper()}_FLAGS={shlex.quote(q(p[k]))}")
        return
    print("GPU  name                              total GB  free GB  bf16")
    for g in gpus:
        print(f"{g['index']:<4} {g['name'][:32]:<33} {g['total_gb']:>8.1f} {g['free_gb']:>8.1f}  {'yes' if bf16_ok(g) else 'no (fp16)'}")
    print(f"\ntraining profile: {p['profile']} GB class ({p['free']:.1f} GB free on the smallest training GPU); "
          f"generation profile: {p['gen_profile']} GB class")
    for w in p["warn"]:
        print("WARNING:", w)
    if len(gpus) > 1:
        print(f"plan: GPU {p['gen_gpu']} generates (baseline runs while the model trains); "
              f"GPUs {p['train_gpus']} train with DDP")
    sel = f"GPUS={','.join(str(g['index']) for g in gpus)}"
    print("\n# 1) smoke test (10-20 min)")
    print(f"CUDA_VISIBLE_DEVICES={p['smoke_gpu']} python scripts/00_smoke_test.py {q(p['smoke'])}".rstrip())
    print("\n# 2) full pipeline (dataset -> baseline -> LoRA -> re-evaluation -> comparison)")
    print(f"{sel} bash run_all.sh            # add JUDGE=1 for the LLM judge, DPO=1 for the optional DPO stage")
    print("\n# flags run_all.sh will use")
    print(f"training   : {q(p['train'])}" + (f"   (accelerate, {p['nproc']} processes)" if p['nproc'] > 1 else ""))
    print(f"generation : {q(p['gen'])}")
    print(f"judge      : {q(p['judge'])}")
    print(f"labeler    : python scripts/10_independent_labeler.py --data data/all.jsonl --n 600 {q(p['labeler'])}")


if __name__ == "__main__":
    main()
