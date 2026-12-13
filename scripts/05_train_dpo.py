"""Stage 5 (OPTIONAL) - preference optimisation (DPO) on top of the SFT model.

This is where the NEGATIVE outputs of the dataset are used: every (gold, negative) pair
becomes a (chosen, rejected) preference pair. DPO explicitly pushes probability mass away
from the typical failure modes (wrong decision, hallucinated ingredient, broken JSON, ...).

Steps: (1) merge the SFT LoRA into the base weights, (2) train a fresh LoRA with DPO.
The LoRA-disabled model serves as the frozen reference policy, so no second copy is loaded.

Usage:
  python scripts/05_train_dpo.py --sft_adapter checkpoints/sft --out checkpoints/dpo
  python scripts/02_generate.py --model checkpoints/dpo/merged_sft --adapter checkpoints/dpo --out outputs/dpo
"""
import argparse
import os

import _common  # noqa: F401
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--sft_adapter", default="checkpoints/sft")
    ap.add_argument("--data", default="data/dpo_train.jsonl")
    ap.add_argument("--out", default="checkpoints/dpo")
    ap.add_argument("--max_pairs", type=int, default=None, help="subsample pairs (faster)")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-5, help="LoRA-DPO typically 1e-5..1e-4")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_length", type=int, default=3072)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--fp16", action="store_true", help="fp16 instead of bf16 (V100, T4, RTX 20xx)")
    ap.add_argument("--qlora", action="store_true", help="load the merged SFT model in 4-bit (low VRAM)")
    ap.add_argument("--max_steps", type=int, default=-1, help="stop after N optimizer steps (smoke test)")
    ap.add_argument("--valid_only", action="store_true",
                    help="use only pairs from VALID inputs (invalid-input pairs are easy and can dominate)")
    a = ap.parse_args()
    dtype = torch.float16 if a.fp16 else torch.bfloat16

    merged = os.path.join(a.out, "merged_sft")
    tok = AutoTokenizer.from_pretrained(a.model)
    if not os.path.exists(os.path.join(merged, "config.json")):
        base = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype)
        PeftModel.from_pretrained(base, a.sft_adapter).merge_and_unload().save_pretrained(merged)
        tok.save_pretrained(merged)
        del base
    kw = {"dtype": dtype}
    if a.qlora:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        kw["device_map"] = {"": int(os.environ.get("LOCAL_RANK", 0))}
    model = AutoModelForCausalLM.from_pretrained(merged, **kw)
    if a.qlora:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    ds = load_dataset("json", data_files=a.data)["train"]
    if a.valid_only:
        ds = ds.filter(lambda r: r["error_type"] not in ("answered_anyway", "answered_no"))
    ds = ds.remove_columns(["id", "error_type"])
    if a.max_pairs:
        ds = ds.shuffle(seed=0).select(range(min(a.max_pairs, len(ds))))
    cfg = DPOConfig(output_dir=a.out, beta=a.beta, learning_rate=a.lr, num_train_epochs=a.epochs,
                    per_device_train_batch_size=a.batch_size, gradient_accumulation_steps=a.grad_accum,
                    gradient_checkpointing=True, bf16=not a.fp16, fp16=a.fp16, max_length=a.max_length,
                    logging_steps=10, max_steps=a.max_steps,
                    save_strategy="epoch", report_to="none", lr_scheduler_type="cosine", warmup_steps=0.05)
    peft_config = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05,
                             target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_config)
    trainer.train()
    trainer.save_model(a.out)
    print(f"DPO adapter saved to {a.out} (base for inference: {merged})")


if __name__ == "__main__":
    main()
