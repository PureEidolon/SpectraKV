# SpectraKV

SpectraKV core implementation and experiment scripts, exported from the original
research project. SpectraKV combines fixed sink/recent and Query Top-K blocks
with prefill-derived spectral lags. The lag-to-block mapping changes at query
block boundaries, with planned incoming KV blocks backed by CPU memory.

## Repository layout

- `kv_src/spectrakv/`: FFT fingerprints, query scoring, cache selection,
  chunked prefill, physical KV buffers, and boundary remapping.
- `kv_src/model_utils.py`: model loading and shared inference helpers.
- `kv_src/baselines/`: Full, StreamingLLM, H2O, SnapKV, and AdaKV adapters
  used by the accuracy runner.
- `experiments/exp6_accuracy/pred_accuracy.py`: original accuracy runner.
- `experiments/exp6_accuracy/pred_accuracy_skv_vis.py`: visualization runner.
- `experiments/exp6_accuracy/run_infinitebench_main_spectrakv_full.sh`:
  full-dataset InfiniteBench batch launch script.
- `scripts/run_pred.sh`: original component-budget comparison launcher.
- `scripts/run_skv_visualization_example.sh` and `kv_src/spectrakv_vis/`:
  visualization launcher, recording, and plotting.
- `evaluation/`: InfiniteBench and LongBench scoring scripts.
- `config/`: task prompts and generation limits.

The core modules are copied unchanged. Launchers use configurable paths instead
of the original workstation paths. The accuracy runners only change a path in
the usage example and escape a percent sign in argparse help text. Datasets,
model weights, experiment outputs, temporary scripts, backups, and paper files
are not included. This export does not include the InfLLM/ShadowKV integrations.

## Installation

Use Python 3.11. Install a CUDA-enabled PyTorch build and FlashAttention matching
your GPU, CUDA, and PyTorch versions, then install the Python dependencies:

```bash
pip install -r requirements.txt
```

The source environment contains PyTorch 2.12.0+cu130, FlashAttention 2.8.3,
Transformers 4.46.0, bitsandbytes 0.49.2, and Accelerate 1.13.0. This records the
export environment, not a guarantee that arbitrary PyTorch/FlashAttention builds
are compatible. GPU inference requires both working CUDA and FlashAttention.
Use a local Llama-3.1-8B-Instruct checkpoint and acquire datasets separately.

## Run InfiniteBench

Run commands from the repository root. `DATA_DIR` is the parent containing
`InfiniteBench/<task>.jsonl`, not the task directory itself.

```bash
export MODEL_PATH=/path/to/Llama-3.1-8B-Instruct
export DATA_DIR=/path/to/datasets
python experiments/exp6_accuracy/pred_accuracy.py \
  --model_path "$MODEL_PATH" --model_name llama-3.1-8b-instruct \
  --method spectrakv_evict --load_4bit --chunk_size 4096 \
  --max_length 131072 --data_dir "$DATA_DIR" \
  --infinitebench_subdir InfiniteBench --num_samples -1 \
  --output_dir results/infinitebench \
  --block_size 128 --total_block_ratio 0.20 \
  --sink_block_ratio 0.02 --recent_block_ratio 0.02 \
  --heavy_block_ratio 0 --query_block_ratio 0.06 --tau_block_ratio 0.10 \
  --tau_query_gate_lambda 0.5 --tau_window 1 --random_fill_seed 2026 \
  --skv_head_budget fixed --skv_query_score w32k7 \
  --skv_query_window 32 --skv_query_kernel 7 \
  --tasks code_debug kv_retrieval longbook_choice_eng longbook_qa_eng \
    longdialogue_qa_eng math_find number_string passkey
```

`--num_samples -1` uses all available input records; `--num_samples 1` runs
one record per task. For temporary runs, use an output directory beginning
with `[TEMP]`. `--load_4bit` quantizes model weights, not the KV cache.
The command explicitly selects S2/R2/Q6/Tau10 with query refinement 0.5;
set `--tau_query_gate_lambda 0` to disable query-based lag refinement.
The original experimental launchers retain their own allocations; inspect
those settings before using them for a particular comparison.

The full-dataset batch launcher accepts `LLAMA_MODEL_PATH`, `DATA_DIR`, and
optional `OUT_ROOT`. Qwen runs only when `QWEN_MODEL_PATH` is explicitly set:

```bash
LLAMA_MODEL_PATH="$MODEL_PATH" DATA_DIR="$DATA_DIR" \
  bash experiments/exp6_accuracy/run_infinitebench_main_spectrakv_full.sh
```

For baseline and visualization options, use the original runner help:

```bash
python experiments/exp6_accuracy/pred_accuracy.py --help
python experiments/exp6_accuracy/pred_accuracy_skv_vis.py --help
```

The retained `--qk_diag` option refers to an optional diagnostic module absent
from the source snapshot; leave it disabled. Standard inference does not use it.

## Scoring

```bash
python evaluation/InfiniteBench/eval_with_official_infinitebench.py \
  --results_path results/infinitebench/InfiniteBench \
  --tasks code_debug kv_retrieval longbook_choice_eng longbook_qa_eng \
    longdialogue_qa_eng math_find number_string passkey
```

The evaluator's `--expected_samples` is a completeness check (default 50), not
an inference limit. Set it to the intended count when evaluating a fixed-size
subset; full tasks have different sizes. The script reports its implemented
aggregation, including mean per-task speedup where matching Full results exist.
This may differ from a ratio of mean latencies. `simple_rouge.py` is the local
lightweight ROUGE-L implementation retained from the project.

## Attribution

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model and dataset licenses
remain with their respective providers.
