#!/usr/bin/env bash

set -u

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_DIR="${DATA_DIR:?Set DATA_DIR to the directory containing InfiniteBench}"
OUT_ROOT="${OUT_ROOT:-$ROOT/results/exp6_accuracy_full}"
TASKS=(
  code_debug
  kv_retrieval
  longbook_choice_eng
  longbook_qa_eng
  longdialogue_qa_eng
  math_find
  number_string
  passkey
)

cd "$ROOT" || exit 1
mkdir -p "$OUT_ROOT"

run_model() {
  local model_name="$1"
  local model_path="$2"
  local model_out="$OUT_ROOT/$model_name"

  printf '\n[IB-MAIN-FULL] %s MODEL_START model=%s method=SpectraKV samples=ALL total=3204 config=S2/R2/Q6/Tau10\n' \
    "$(date '+%F %T')" "$model_name"

  python -u experiments/exp6_accuracy/pred_accuracy.py \
    --model_path "$model_path" \
    --model_name "$model_name" \
    --method spectrakv_evict \
    --load_4bit \
    --chunk_size 4096 \
    --max_length 131072 \
    --data_dir "$DATA_DIR" \
    --infinitebench_subdir InfiniteBench \
    --num_samples -1 \
    --output_dir "$model_out" \
    --block_size 128 \
    --total_block_ratio 0.20 \
    --sink_block_ratio 0.02 \
    --recent_block_ratio 0.02 \
    --heavy_block_ratio 0.00 \
    --query_block_ratio 0.06 \
    --tau_block_ratio 0.10 \
    --corr_threshold 0.8 \
    --tau_window 1 \
    --random_fill_seed 2026 \
    --skv_head_budget fixed \
    --skv_query_score w32k7 \
    --skv_query_window 32 \
    --skv_query_kernel 7 \
    --skv_query_pooling maxpool \
    --skv_query_gqa_func mean \
    --skv_query_chunk_size 8 \
    --tasks "${TASKS[@]}"
  local rc=$?

  printf '[IB-MAIN-FULL] %s MODEL_END model=%s exit_code=%d output=%s/InfiniteBench\n' \
    "$(date '+%F %T')" "$model_name" "$rc" "$model_out"
  return "$rc"
}

failed=0
run_model llama-3.1-8b-instruct "${LLAMA_MODEL_PATH:?Set LLAMA_MODEL_PATH}" || failed=1

if (( failed == 0 )) && [[ -n "${QWEN_MODEL_PATH:-}" ]]; then
  run_model qwen2.5-7b-instruct "$QWEN_MODEL_PATH" || failed=1
else
  printf '[IB-MAIN-FULL] %s QWEN_SKIPPED (Llama failed or QWEN_MODEL_PATH not set)\n' "$(date '+%F %T')"
fi

printf '\n[IB-MAIN-FULL] %s RUN_FINISHED failed=%d output=%s\n' \
  "$(date '+%F %T')" "$failed" "$OUT_ROOT"

exit "$failed"
