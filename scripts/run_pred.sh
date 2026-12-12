#!/usr/bin/env bash

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT" || exit 1

unset SKV_BLOCK_DIAG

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

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the model directory}"
MODEL_NAME="llama-3.1-8b-instruct"
DATA_DIR="${DATA_DIR:?Set DATA_DIR to the dataset parent directory}"
IB_SUBDIR="InfiniteBench-50samples"
OUTPUT_BASE="${OUTPUT_BASE:-$PROJECT_ROOT/results/exp6_accuracy/llama-3.1-8b-instruct}"

COMMON_ARGS=(
  --model_path "${MODEL_PATH}"
  --model_name "${MODEL_NAME}"
  --load_4bit
  --chunk_size 4096
  --max_length 131072
  --data_dir "${DATA_DIR}"
  --infinitebench_subdir "${IB_SUBDIR}"
  --num_samples 50
  --output_dir "${OUTPUT_BASE}"
)

run_skv() {
  local HEAVY="$1"
  local QUERY="$2"
  local TAU="$3"
  local LABEL="$4"

  echo
  echo "================================================================"
  echo "METHOD: ${LABEL}"
  echo "================================================================"

  python experiments/exp6_accuracy/pred_accuracy.py \
    "${COMMON_ARGS[@]}" \
    --method spectrakv_evict \
    --block_size 128 \
    --corr_threshold 0.8 \
    --sink_ratio 0.02 \
    --recent_ratio 0.02 \
    --local_ratio 0.02 \
    --column_topk_ratio 0.10 \
    --total_block_ratio 0.20 \
    --sink_block_ratio 0.02 \
    --recent_block_ratio 0.02 \
    --heavy_block_ratio "${HEAVY}" \
    --query_block_ratio "${QUERY}" \
    --tau_block_ratio "${TAU}" \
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
}

run_h2o() {
  echo
  echo "================================================================"
  echo "METHOD: h2o-H0.10-R0.10-W32-PHYS"
  echo "================================================================"

  python experiments/exp6_accuracy/pred_accuracy.py \
    "${COMMON_ARGS[@]}" \
    --method h2o \
    --hh_ratio 0.10 \
    --h2o_recent_ratio 0.10 \
    --h2o_score_window 32 \
    --h2o_score_query_chunk_size 8 \
    --tasks "${TASKS[@]}"
}

run_streamingllm() {
  echo
  echo "================================================================"
  echo "METHOD: streamingllm-S4-B0.20-FIXBUF-V6"
  echo "================================================================"

  python experiments/exp6_accuracy/pred_accuracy.py \
    "${COMMON_ARGS[@]}" \
    --method streamingllm \
    --sink_size 4 \
    --budget_ratio 0.20 \
    --tasks "${TASKS[@]}"
}

run_snapkv128k() {
  echo
  echo "================================================================"
  echo "METHOD: snapkv128k-W32-B0.05"
  echo "================================================================"

  python experiments/exp6_accuracy/pred_accuracy.py \
    "${COMMON_ARGS[@]}" \
    --method snapkv128k \
    --snapkv_window_size 32 \
    --snapkv_budget_ratio 0.05 \
    --snapkv_kernel_size 5 \
    --snapkv_capacity 0 \
    --tasks "${TASKS[@]}"
}

FAILED=0

# 1. SKV 正式主配置
if ! run_skv \
  0.00 \
  0.06 \
  0.10 \
  "spectrakv_B0.20_[s0.02,r0.02,h0.00,q0.06,t0.10,rand0.00]_CT0.8_TW1_RS2026_DTAU_FAKV_QOBS-W32-K7-GQAmean-PHYSV1"
then
  echo "❌ 主配置 SKV 运行失败"
  FAILED=1
fi

# 2. H2O
if (( FAILED == 0 )); then
  if ! run_h2o; then
    echo "❌ H2O 运行失败"
    FAILED=1
  fi
fi

# 3. StreamingLLM
if (( FAILED == 0 )); then
  if ! run_streamingllm; then
    echo "❌ StreamingLLM 运行失败"
    FAILED=1
  fi
fi

# 4. SnapKV128K
if (( FAILED == 0 )); then
  if ! run_snapkv128k; then
    echo "❌ SnapKV128K 运行失败"
    FAILED=1
  fi
fi

# 5. 去掉固定 Query Top-K，补 0.06 Random
if (( FAILED == 0 )); then
  if ! run_skv \
    0.00 \
    0.00 \
    0.10 \
    "spectrakv_B0.20_[s0.02,r0.02,h0.00,q0.00,t0.10,rand0.06]_CT0.8_TW1_RS2026_DTAU_FAKV_QOBS-W32-K7-GQAmean-PHYSV1"
  then
    echo "❌ no-query 消融运行失败"
    FAILED=1
  fi
fi

# 6. 去掉 Query，并将其 0.06 配额转给 Tau
if (( FAILED == 0 )); then
  if ! run_skv \
    0.00 \
    0.00 \
    0.16 \
    "spectrakv_B0.20_[s0.02,r0.02,h0.00,q0.00,t0.16,rand0.00]_CT0.8_TW1_RS2026_DTAU_FAKV_QOBS-W32-K7-GQAmean-PHYSV1"
  then
    echo "❌ Query-to-Tau 消融运行失败"
    FAILED=1
  fi
fi

# 7. Tau 0.08，Random 0.02
if (( FAILED == 0 )); then
  if ! run_skv \
    0.00 \
    0.06 \
    0.08 \
    "spectrakv_B0.20_[s0.02,r0.02,h0.00,q0.06,t0.08,rand0.02]_CT0.8_TW1_RS2026_DTAU_FAKV_QOBS-W32-K7-GQAmean-PHYSV1"
  then
    echo "❌ Tau0.08 消融运行失败"
    FAILED=1
  fi
fi

# 8. Tau 0.04，Random 0.06
if (( FAILED == 0 )); then
  if ! run_skv \
    0.00 \
    0.06 \
    0.04 \
    "spectrakv_B0.20_[s0.02,r0.02,h0.00,q0.06,t0.04,rand0.06]_CT0.8_TW1_RS2026_DTAU_FAKV_QOBS-W32-K7-GQAmean-PHYSV1"
  then
    echo "❌ Tau0.04 消融运行失败"
    FAILED=1
  fi
fi

# 9. Tau 0，Random 0.10
if (( FAILED == 0 )); then
  if ! run_skv \
    0.00 \
    0.06 \
    0.00 \
    "spectrakv_B0.20_[s0.02,r0.02,h0.00,q0.06,t0.00,rand0.10]_CT0.8_TW1_RS2026_DTAU_FAKV_QOBS-W32-K7-GQAmean-PHYSV1"
  then
    echo "❌ Tau0.00 消融运行失败"
    FAILED=1
  fi
fi

echo
echo "================================================================"

if (( FAILED == 0 )); then
  echo "✅ 所有方法和 8 个任务运行完成"
else
  echo "❌ 某个方法运行失败，后续方法已停止"
  echo "当前终端不会退出，可以检查报错后重新执行脚本断点续跑"
fi

echo "结果目录：${OUTPUT_BASE}/${IB_SUBDIR}"
echo "================================================================"
