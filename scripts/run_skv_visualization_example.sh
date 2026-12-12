#!/usr/bin/env bash

PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
MODEL_PATH="${MODEL_PATH:-}"
DATA_DIR="${DATA_DIR:?Set DATA_DIR to the dataset parent directory}"
TASK="${TASK:-code_debug}"
SAMPLE_IDX="${SAMPLE_IDX:-8}"
VIS_DIR="${VIS_DIR:-$PROJECT_ROOT/results/skv_visualization}"

if [ -z "$MODEL_PATH" ]; then
  echo "Please set MODEL_PATH first, for example:"
  echo "export MODEL_PATH=/path/to/Meta-Llama-3.1-8B-Instruct"
  exit 1
fi

cd "$PROJECT_ROOT" || exit 1

python experiments/exp6_accuracy/pred_accuracy_skv_vis.py \
  --model_path "$MODEL_PATH" \
  --model_name llama-3.1-8b-instruct \
  --method spectrakv_evict \
  --tasks "$TASK" \
  --data_dir "$DATA_DIR" \
  --infinitebench_subdir InfiniteBench-50samples \
  --num_samples 50 \
  --max_length 131072 \
  --load_4bit \
  --chunk_size 4096 \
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
  --tau_query_gate_lambda 0.50 \
  --skv_vis \
  --skv_vis_sample_idx "$SAMPLE_IDX" \
  --skv_vis_layers 16 20 24 28 \
  --skv_vis_kv_heads 0 1 5 7 \
  --skv_vis_max_decode_steps 512 \
  --skv_vis_qk_percentile 99 \
  --skv_vis_oracle_device gpu \
  --skv_vis_dir "$VIS_DIR"
