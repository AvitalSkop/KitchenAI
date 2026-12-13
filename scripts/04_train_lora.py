"""Stage 4 - LoRA supervised fine-tuning (SFT) on the training split.

Loss is computed on the assistant completion only (prompt-completion dataset format),
so the model learns to PRODUCE the JSON answer, not to reproduce the system prompt.

Single GPU:   python scripts/04_train_lora.py --out checkpoints/sft
Multi GPU:    accelerate launch --num_processes 4 scripts/04_train_lora.py --out checkpoints/sft
Low VRAM:     python scripts/04_train_lora.py --qlora --batch_size 2 --grad_accum 8

Effective batch size = batch_size x grad_accum x num_gpus (default 4 x 4 x 1 = 16).
"""
import argparse
import os

import _common  # noqa: F401
import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--train", default="data/sft_train.jsonl")
    ap.add_argument("--val", default="data/sft_val.jsonl")
    ap.add_argument("--out", default="checkpoints/sft")
    # LoRA
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--qlora", action="store_true", help="load the base model in 4-bit (QLoRA) to save VRAM")
    # optimisation
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=4, help="per-device batch size")
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--max_length", type=int, default=3072, help="prompt+answer tokens (longest example is ~2k)")
    ap.add_argument("--no_grad_ckpt", action="store_true", help="disable gradient checkpointing (faster, more VRAM)")
    ap.add_argument("--attn", default="sdpa", help="sdpa | flash_attention_2 (if installed)")
    ap.add_argument("--fp16", action="store_true", help="use fp16 instead of bf16 (V100, T4, RTX 20xx)")
    ap.add_argument("--eval_steps", type=int, default=50)
    ap.add_argument("--max_steps", type=int, default=-1, help="stop after N optimizer steps (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    dtype = torch.float16 if a.fp16 else torch.bfloat16
    kw = {"dtype": dtype, "attn_implementation": a.attn}
    if a.qlora:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=dtype)
        kw["device_map"] = {"": int(os.environ.get("LOCAL_RANK", 0))}
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw)
    if a.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not a.no_grad_ckpt)

    peft_config = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                             target_modules="all-linear", task_type="CAUSAL_LM")
    ds = load_dataset("json", data_files={"train": a.train, "val": a.val})
    cfg = SFTConfig(
        output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=0.03, per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum, gradient_checkpointing=not a.no_grad_ckpt,
        bf16=not a.fp16, fp16=a.fp16, max_length=a.max_length, logging_steps=10, eval_strategy="steps",
        eval_steps=a.eval_steps, save_strategy="steps", save_steps=a.eval_steps, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,  # keep the best checkpoint
        max_steps=a.max_steps, report_to="none", seed=a.seed,
        completion_only_loss=True,  # loss only on the assistant JSON
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"], eval_dataset=ds["val"],
                         processing_class=tok, peft_config=peft_config)
    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model(a.out)       # saves only the LoRA adapter (~tens of MB)
    tok.save_pretrained(a.out)
    print(f"LoRA adapter saved to {a.out}")


if __name__ == "__main__":
    main()
