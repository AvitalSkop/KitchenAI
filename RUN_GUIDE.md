# Kitchen AI: how to run it (step by step)

This guide takes you from an empty GPU machine to the final comparison table. Every command is meant
to be copied as is. Settings are picked **from the free memory of the GPUs you let it use**, so the same
commands work on an 80 GB card, a 16 GB card or several cards.

Total time on one 24 GB GPU: roughly 3 to 4 hours (most of it is LoRA training). With 2+ GPUs it is shorter,
because the baseline is generated while the model trains.

---

## 0. What is in the package

| path | what it is |
|---|---|
| `RUN_GUIDE.md` | this file |
| `README.md` | the project: design decisions and why, dataset, metrics, limitations |
| `run_all.sh` | the whole pipeline in one command |
| `requirements.txt` | Python packages |
| `kitchen_ai/` | library code (knowledge base, solver, data generator, verifier, metrics, judge, inference) |
| `kitchen_ai/kb/` | the knowledge base as JSON: ingredients, substitutions, recipes |
| `scripts/check_gpus.py` | looks at your GPUs and prints the right settings and commands |
| `scripts/00_smoke_test.py` | 10-20 min test of every stage with tiny settings |
| `scripts/01` … `10` | the pipeline stages (each has `--help`) |
| `tests/` | 1,390 CPU tests of the knowledge base (`pytest -q tests`) |
| `data/samples.md`, `data/stats.json` | one example of every category + dataset statistics (the full data is rebuilt by `scripts/01`, identical every time) |
| `review/review_sheet.md` (+ `.csv`) | 150 examples for the manual review |
| `review/kb_report.md` | the whole knowledge base in readable form |
| `review/audit_report.json`, `review/meta_eval.json` | results of the automatic data checks |

---

## 1. Installation (once)

Linux + NVIDIA driver. Python 3.10-3.12.

```bash
cd kitchen-ai
python -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
#   -> must print True and the number of GPUs
pytest -q tests          # CPU, ~1 second: 1390 passed
```

* **If vLLM does not install** (it must match your CUDA / torch versions): remove the `vllm` line from
  `requirements.txt` and install again. Everything also runs with `--backend hf`, only slower.
  `check_gpus.py` picks hf by itself only on small GPUs, so without vLLM run with `BACKEND=hf`
  (`BACKEND=hf GPUS=0 bash run_all.sh`) or add `--backend hf` to the generation flags (§5).

* **Gemma (judge) is a gated model:** accept its licence on huggingface.co/google/gemma-3-12b-it, then
  `huggingface-cli login`. Qwen needs no login.
* Models are downloaded on first use to `~/.cache/huggingface` (Qwen3-4B ≈ 8 GB, Gemma-3-12B ≈ 24 GB).
  To put them elsewhere: `export HF_HOME=/path/with/space`.

---

## 2. Choose the GPUs and let the script pick the settings

See which GPUs are free right now:

```bash
nvidia-smi
```

Then tell `check_gpus.py` which ones you may use (indices as in `nvidia-smi`):

```bash
python scripts/check_gpus.py --gpus 0          # one GPU
python scripts/check_gpus.py --gpus 2,3        # two GPUs
```

It prints a table of those GPUs (total and **free** memory, bf16 support), the memory profile it chose,
the exact smoke-test command, the full-run command, and the flags it will use for training, generation,
the judge and the labeler. It uses **free** memory, so on a shared server it leaves room for the other jobs.

How the GPUs are used:

* **1 GPU:** every stage runs on it, one after the other.
* **2+ GPUs:** the GPU with the most free memory does all generation (the baseline runs **while** the
  other GPUs train), and the remaining GPUs train together with DDP. The effective batch size is kept at
  16 whatever the number of GPUs, so results are comparable across machines.
* The judge (optional) uses one GPU, or 2 with tensor parallelism when one is not enough.

---

## 3. Smoke test (do this first, 10-20 minutes)

Copy the command `check_gpus.py` printed under "smoke test", for example:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/00_smoke_test.py
```

It runs every stage (dataset, checks, baseline generation, evaluation, LoRA, generation with the adapter,
comparison, DPO) on tiny settings and stops at the first one that fails, naming it. The numbers it
produces mean nothing; it only proves that the environment works. Delete `smoke/` afterwards.

---

## 4. Full run (one command)

```bash
GPUS=0 bash run_all.sh                      # the GPUs you chose in §2
GPUS=0,1 JUDGE=1 bash run_all.sh            # + LLM judge (Gemma-3-12B) on 300 test answers per model
GPUS=0,1 JUDGE=1 DPO=1 bash run_all.sh      # + the optional DPO stage
```

Because it takes hours, run it so that it survives a closed terminal:

```bash
tmux new -s kitchen            # then run the command inside; detach with Ctrl-b d, come back with: tmux attach -t kitchen
# or
nohup env GPUS=0 bash run_all.sh > logs/run_all.log 2>&1 &
```

What it does, in order:

1. builds the 7,000-input dataset (CPU, ~30 s) and **stops if any data check fails**
   (`07_meta_eval`: gold 100% / negatives 100%; `08_audit_dataset`: distribution, leakage, invariants);
2. generates the baseline answers (zero-shot Qwen3-4B) for the 2,083 test inputs;
3. trains the LoRA adapter on the train split (keeps the checkpoint with the best eval loss);
4. generates answers with the adapter on the **same** test inputs and evaluates both runs;
5. (DPO=1) trains DPO on 3,000 (gold, wrong) pairs from valid inputs and evaluates it;
6. writes the comparison.

Options: `PROFILE=16` forces a memory profile (80 / 40 / 24 / 16 / 12); `SKIP_DATA=1` reuses `data/`;
`MODEL=...` changes the base model; `JUDGE_MODEL=google/gemma-3-27b-it` uses a stronger judge
(needs ~55 GB free on the generation GPU, e.g. an A100 80GB; keep the judge outside the Qwen family).

Rough times (assumptions, not measured):

| stage | 1× 80 GB (A100/H100) | 1× 24 GB (RTX 4090 / A10) | 1× 16 GB (QLoRA) |
|---|---|---|---|
| generation, 2,083 inputs (vLLM) | 4-8 min | 8-15 min | 10-20 min |
| LoRA SFT, 2 epochs, 4,680 examples | 40-70 min | 1.5-2.5 h | 2.5-4 h |
| judge, 300 answers per model | 3-5 min | 10-20 min (4-bit) | 10-20 min (4-bit) |
| DPO, 3,000 pairs | 30-60 min | 1-2 h | 2-3 h |

---

## 5. If you prefer to run stage by stage

Use the flags `check_gpus.py` printed (shown below as `<TRAIN_FLAGS>`, `<GEN_FLAGS>`, `<JUDGE_FLAGS>`),
or take them from the table in §6.

```bash
# data + checks (CPU)
python scripts/01_build_dataset.py --n 7000
python scripts/07_meta_eval.py --data data/all.jsonl --out outputs/meta_eval.json
python scripts/08_audit_dataset.py
python scripts/09_kb_report.py

# baseline
CUDA_VISIBLE_DEVICES=0 python scripts/02_generate.py --out outputs/baseline <GEN_FLAGS>
python scripts/03_evaluate.py --run outputs/baseline

# LoRA (one GPU)
CUDA_VISIBLE_DEVICES=0 python scripts/04_train_lora.py --out checkpoints/sft <TRAIN_FLAGS>
# LoRA (several GPUs, e.g. 3)
CUDA_VISIBLE_DEVICES=1,2,3 accelerate launch --num_processes 3 scripts/04_train_lora.py --out checkpoints/sft <TRAIN_FLAGS>

# fine-tuned model on the same test set
CUDA_VISIBLE_DEVICES=0 python scripts/02_generate.py --adapter checkpoints/sft --out outputs/sft <GEN_FLAGS>
python scripts/03_evaluate.py --run outputs/sft

# comparison
python scripts/06_compare.py --runs baseline=outputs/baseline sft=outputs/sft

# optional: judge on both runs (re-run 03 with the judge)
python scripts/03_evaluate.py --run outputs/baseline <JUDGE_FLAGS>
python scripts/03_evaluate.py --run outputs/sft <JUDGE_FLAGS>
python scripts/07_meta_eval.py --data data/test.jsonl --judge_model google/gemma-3-12b-it   # is the judge reliable?

# optional: DPO
python scripts/05_train_dpo.py --sft_adapter checkpoints/sft --out checkpoints/dpo --max_pairs 3000 --valid_only <TRAIN_FLAGS with --batch_size 1 --grad_accum 16>
python scripts/02_generate.py --model checkpoints/dpo/merged_sft --adapter checkpoints/dpo --out outputs/dpo <GEN_FLAGS>
python scripts/03_evaluate.py --run outputs/dpo
python scripts/06_compare.py --runs baseline=outputs/baseline sft=outputs/sft dpo=outputs/dpo
```

---

## 6. Settings by free memory per GPU (what `check_gpus.py` chooses)

| free memory per GPU | training flags (1 GPU) | generation flags | judge flags |
|---|---|---|---|
| ≥ 70 GB (A100-80, H100) | `--batch_size 8 --grad_accum 2` | `--gpu_memory_utilization <free−1 GB ÷ total>` | `--judge_model google/gemma-3-12b-it` |
| 36-70 GB (A100-40, A6000, L40S) | `--batch_size 4 --grad_accum 4` | same | same if ≥ 32 GB free |
| 20-36 GB (RTX 3090/4090, A10, L4, V100-32) | `--batch_size 2 --grad_accum 8` | same | 2 GPUs: `--judge_tensor_parallel 2`; else `--judge_backend hf --judge_4bit` |
| 14-20 GB (V100-16, T4, RTX 4080) | `--batch_size 2 --grad_accum 8 --qlora` | `--max_model_len 3072` + utilization | `--judge_backend hf --judge_4bit` |
| 9-14 GB (RTX 3060/4070) | `--batch_size 1 --grad_accum 16 --qlora --max_length 2560` | `--backend hf --load_in_4bit --batch_size 8` | `--judge_model google/gemma-3-4b-it --judge_backend hf --judge_4bit` |
| < 9 GB | not supported: free a GPU first | | |

* With N training GPUs, `grad_accum` is divided by N (effective batch stays 16).
* **No bf16** (V100, T4, RTX 20xx, detected automatically): training gets `--fp16`, generation
  `--dtype float16`, judge `--judge_dtype float16`.
* vLLM's `--gpu_memory_utilization` is a fraction of the card's **total** memory, so on a shared card
  it must not exceed what is free; `check_gpus.py` computes it. If another job grows meanwhile, lower it.

---

## 7. The data checks that need a person or a big GPU

1. **Manual review (required before the final run counts):** open `review/review_sheet.md` (150 examples,
   every category) and tick label / explanation / recipe. Target: 0 errors. Write any error in the notes
   column of `review_sheet.csv` and send it back; it is fixed in the generator, not by hand.
2. **Independent LLM check (optional, GPU):** a different, larger model re-checks 600 gold answers;
   read the disagreements it lists.
   ```bash
   python scripts/10_independent_labeler.py --data data/all.jsonl --n 600 <labeler flags from check_gpus.py>
   # -> outputs/labeler/agreement.json and outputs/labeler/disagreements.md
   ```

---

## 8. Results: what to look at and what to send back

| file | content |
|---|---|
| `outputs/comparison.md` / `.png` | before/after table, per category, per hard case (held-out templates, near-boundary, counterfactual…), McNemar p-value, confusion matrices |
| `outputs/<run>/metrics.json` | every metric for one run |
| `outputs/<run>/per_example.jsonl` | every check per test example (for error analysis) |
| `logs/` | the console output of every stage |

Send back `outputs/comparison.md`, `outputs/comparison.png`, both `metrics.json` files and `logs/train_sft.log`;
they fill the results slide of the deck.

---

## 9. Troubleshooting

| symptom | fix |
|---|---|
| `CUDA out of memory` while training | re-run with the next smaller profile: `PROFILE=16` (or 12), or lower `--batch_size` and raise `--grad_accum` by the same factor |
| `CUDA out of memory` / "not enough KV cache" in vLLM | lower `--gpu_memory_utilization` (someone else is using the card), or `--max_model_len 3072` |
| vLLM fails to import / start | use `--backend hf` for generation (`--judge_backend hf` for the judge) |
| `bf16 is not supported` | add `--fp16` (training) and `--dtype float16` (generation); `check_gpus.py` does this automatically |
| 401 / gated repo for Gemma | accept the licence on Hugging Face and `huggingface-cli login` |
| the audit (`08`) fails | do not train; send `outputs/audit/audit_report.json` |
| a stage failed in `run_all.sh` | fix it and re-run with `SKIP_DATA=1` (already-built data is reused) |
| DDP hangs at start | `export NCCL_P2P_DISABLE=1` (some consumer cards), or train on one GPU |
