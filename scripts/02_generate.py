"""Stage 2 - run a model (base or base+LoRA adapter) on the test set and save raw outputs.

Usage:
  # baseline (zero-shot, same system prompt)
  python scripts/02_generate.py --model Qwen/Qwen3-4B-Instruct-2507 --out outputs/baseline
  # after fine-tuning
  python scripts/02_generate.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter checkpoints/sft --out outputs/sft
"""
import argparse
import os
import time

import _common  # noqa: F401
from _common import read_jsonl, write_json, write_jsonl
from kitchen_ai.inference import generate
from kitchen_ai.prompts import build_messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter (optional)")
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--out", required=True, help="run directory, e.g. outputs/baseline")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N examples (debug)")
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=16, help="HF backend only")
    ap.add_argument("--tensor_parallel", type=int, default=1, help="vLLM: number of GPUs to shard the model on")
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--lora_rank", type=int, default=64, help="vLLM: max LoRA rank (>= rank used in training)")
    ap.add_argument("--load_in_4bit", action="store_true", help="HF backend only (low-VRAM GPUs)")
    ap.add_argument("--enable_thinking", action="store_true",
                    help="Qwen3 hybrid models only: allow <think> blocks (stripped before parsing)")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"],
                    help="float16 for GPUs without bf16 support (V100, T4, RTX 20xx)")
    a = ap.parse_args()

    data = read_jsonl(a.data)[: a.limit]
    t0 = time.time()
    outs = generate(a.model, [build_messages(e["input_text"]) for e in data], adapter=a.adapter,
                    backend=a.backend, max_new_tokens=a.max_new_tokens, batch_size=a.batch_size,
                    tensor_parallel=a.tensor_parallel, gpu_memory_utilization=a.gpu_memory_utilization,
                    max_model_len=a.max_model_len, enable_thinking=a.enable_thinking,
                    load_in_4bit=a.load_in_4bit, lora_rank=a.lora_rank, dtype=a.dtype)
    dt = time.time() - t0
    write_jsonl(os.path.join(a.out, "predictions.jsonl"),
                [{"id": e["id"], "output": o} for e, o in zip(data, outs)])
    write_json(os.path.join(a.out, "run_info.json"),
               {**vars(a), "n": len(data), "seconds": dt, "sec_per_example": dt / max(1, len(data))})
    print(f"saved {len(outs)} predictions to {a.out}/predictions.jsonl ({dt:.0f}s)")


if __name__ == "__main__":
    main()
