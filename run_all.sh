#!/usr/bin/env bash
# Full Kitchen AI pipeline: dataset -> audit -> baseline -> LoRA SFT -> re-evaluation -> comparison
# (+ optional LLM judge, optional DPO). Settings are chosen automatically from the FREE memory of the
# GPUs you allow it to use (scripts/check_gpus.py); see RUN_GUIDE.md.
#
#   GPUS=0 bash run_all.sh                 # one GPU
#   GPUS=0,1 bash run_all.sh               # two GPUs: baseline generation runs while the other GPU trains
#   GPUS=0,1,2,3 JUDGE=1 DPO=1 bash run_all.sh
#   GPUS=0 PROFILE=16 bash run_all.sh      # force a memory profile (80 / 40 / 24 / 16 / 12)
#   SKIP_DATA=1 ...                        # reuse an existing data/ folder
#   BACKEND=hf ...                         # no vLLM installed: use Hugging Face generation
#   Re-running resumes: a stage whose output already exists is skipped (FRESH=1 redoes everything;
#   delete outputs/<run>/metrics.json to re-evaluate one run).
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}   # avoid FlashInfer JIT (needs a matching nvcc)
GPUS=${GPUS:-0}
mkdir -p logs outputs checkpoints
if [ "${FRESH:-0}" = "1" ]; then rm -rf outputs/baseline outputs/sft outputs/dpo checkpoints/sft checkpoints/dpo; fi
done_ () { [ -f "$1" ] && echo "   (skip: $1 exists)"; }

PARGS="--gpus $GPUS"; if [ -n "${PROFILE:-}" ]; then PARGS="$PARGS --profile $PROFILE"; fi
python scripts/check_gpus.py $PARGS                     # prints the plan
eval "$(python scripts/check_gpus.py $PARGS --emit-env)"  # sets GEN_GPU TRAIN_GPUS NPROC *_FLAGS
JUDGE_ARGS=""; if [ "${JUDGE:-0}" = "1" ]; then JUDGE_ARGS="$JUDGE_FLAGS"; fi
if [ "${BACKEND:-}" = "hf" ]; then   # no vLLM on this machine: Hugging Face generation for everything
  GEN_FLAGS="$(echo "$GEN_FLAGS" | sed -E 's/--gpu_memory_utilization [0-9.]+//; s/--backend hf//') --backend hf"
  if [ -n "$JUDGE_ARGS" ] && [[ "$JUDGE_ARGS" != *"--judge_backend hf"* ]]; then
    JUDGE_ARGS="$(echo "$JUDGE_ARGS" | sed -E 's/--judge_tensor_parallel [0-9]+//') --judge_backend hf --judge_4bit"
  fi
fi


if [ "${SKIP_DATA:-0}" != "1" ]; then
  echo "== 1. dataset + checks (CPU) =="
  python scripts/01_build_dataset.py --n 7000
  python scripts/07_meta_eval.py --data data/all.jsonl --out outputs/meta_eval.json   # must be 1.0 / 1.0
  python scripts/08_audit_dataset.py                                                  # exits 1 on failure
  python scripts/09_kb_report.py
fi

train_sft () {
  if [ "$NPROC" -gt 1 ]; then
    CUDA_VISIBLE_DEVICES=$TRAIN_GPUS accelerate launch --num_processes "$NPROC" \
      scripts/04_train_lora.py --model "$MODEL" --out checkpoints/sft $TRAIN_FLAGS
  else
    CUDA_VISIBLE_DEVICES=$TRAIN_GPUS python scripts/04_train_lora.py --model "$MODEL" --out checkpoints/sft $TRAIN_FLAGS
  fi
}

echo "== 2-3. baseline generation + LoRA fine-tuning =="
NEED_BASE=1; done_ outputs/baseline/predictions.jsonl && NEED_BASE=0
NEED_SFT=1; done_ checkpoints/sft/adapter_config.json && NEED_SFT=0
if [ "$NEED_BASE" = "0" ] && [ "$NEED_SFT" = "1" ]; then
  train_sft 2>&1 | tee logs/train_sft.log
elif [ "$NEED_BASE" = "1" ] && [ "$NEED_SFT" = "0" ]; then
  CUDA_VISIBLE_DEVICES=$GEN_GPU python scripts/02_generate.py --model "$MODEL" --out outputs/baseline $GEN_FLAGS \
    2>&1 | tee logs/baseline_generate.log
elif [ "$NEED_BASE" = "0" ] && [ "$NEED_SFT" = "0" ]; then
  :
elif [ "$GEN_GPU" != "$TRAIN_GPUS" ] && [[ ",$TRAIN_GPUS," != *",$GEN_GPU,"* ]]; then
  # different GPUs: run both at the same time
  CUDA_VISIBLE_DEVICES=$GEN_GPU python scripts/02_generate.py --model "$MODEL" --out outputs/baseline $GEN_FLAGS \
    > logs/baseline_generate.log 2>&1 &
  BASE_PID=$!
  train_sft 2>&1 | tee logs/train_sft.log
  wait $BASE_PID || { echo "baseline generation failed, see logs/baseline_generate.log"; exit 1; }
else
  CUDA_VISIBLE_DEVICES=$GEN_GPU python scripts/02_generate.py --model "$MODEL" --out outputs/baseline $GEN_FLAGS \
    2>&1 | tee logs/baseline_generate.log
  train_sft 2>&1 | tee logs/train_sft.log
fi

echo "== 4. re-evaluation on the SAME test set =="
done_ outputs/sft/predictions.jsonl || \
CUDA_VISIBLE_DEVICES=$GEN_GPU python scripts/02_generate.py --model "$MODEL" --adapter checkpoints/sft \
  --out outputs/sft $GEN_FLAGS 2>&1 | tee logs/sft_generate.log
# the judge may need 2 GPUs (tensor parallel): give it all of them. metrics.json is written only when evaluation
# (incl. the judge) finished; verifier-only results are saved first in metrics_verifier.json.
for R in baseline sft; do
  done_ outputs/$R/metrics.json || \
  CUDA_VISIBLE_DEVICES=$ALL_GPUS python scripts/03_evaluate.py --run outputs/$R $JUDGE_ARGS 2>&1 | tee logs/eval_$R.log
done
RUNS="baseline=outputs/baseline sft=outputs/sft"

if [ "${DPO:-0}" = "1" ]; then
  echo "== optional: DPO on (gold, negative) pairs =="
  DPO_FLAGS=$(echo "$TRAIN_FLAGS" | sed -E 's/--batch_size [0-9]+/--batch_size 1/; s/--grad_accum [0-9]+/--grad_accum 16/; s/--max_length [0-9]+//')
  done_ checkpoints/dpo/adapter_config.json || \
  CUDA_VISIBLE_DEVICES=${TRAIN_GPUS%%,*} python scripts/05_train_dpo.py --model "$MODEL" --sft_adapter checkpoints/sft \
    --out checkpoints/dpo --max_pairs 3000 --valid_only $DPO_FLAGS 2>&1 | tee logs/train_dpo.log
  done_ outputs/dpo/predictions.jsonl || \
  CUDA_VISIBLE_DEVICES=$GEN_GPU python scripts/02_generate.py --model checkpoints/dpo/merged_sft --adapter checkpoints/dpo \
    --out outputs/dpo $GEN_FLAGS 2>&1 | tee logs/dpo_generate.log
  done_ outputs/dpo/metrics.json || \
  CUDA_VISIBLE_DEVICES=$ALL_GPUS python scripts/03_evaluate.py --run outputs/dpo $JUDGE_ARGS 2>&1 | tee logs/eval_dpo.log
  RUNS="$RUNS dpo=outputs/dpo"
fi

echo "== 5. comparison =="
python scripts/06_compare.py --runs $RUNS
echo "done -> outputs/comparison.md, outputs/comparison.png (logs in logs/)"
