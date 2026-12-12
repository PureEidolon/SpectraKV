# BUILD_ID: SKV_QUERY_OBS_V2_PHYSV3_VIS_HOOKS_20260731
# CANONICAL_FILENAMES: streamingllm.py, h2o.py, pred_accuracy.py
"""
Exp6: SpectraKV Dynamic-Tau Eviction — 独立推理脚本

SpectraKV 分支固定使用 Query Top-K + Dynamic-Tau + FAKV。
StreamingLLM/H2O helper APIs are imported lazily so one baseline cannot break another.
支持数据集：LongBench + InfiniteBench（自动检测子目录）

用法：
    python experiments/exp6_accuracy/pred_accuracy.py \
        --model_path /path/to/model \
        --model_name llama-3.1-8b-instruct \
        --method spectrakv_evict \
        --tasks hotpotqa narrativeqa longbook_qa_eng \
        --data_dir /path/to/datasets \
        --num_samples 50 \
        --total_block_ratio 0.20 \
        --sink_block_ratio 0.02 --recent_block_ratio 0.02 \
        --heavy_block_ratio 0.00 --query_block_ratio 0.06 \
        --tau_block_ratio 0.10 --random_fill_seed 2026
"""

import re
import os
import sys
import time
import json
import types
import argparse
import zlib
import gc
import torch
import numpy as np
import random
from pathlib import Path
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from transformers import DynamicCache
from kv_src.model_utils import (
    seed_everything, load_model, patch_attention,
    build_chat, post_process, load_data,
)
from kv_src.baselines import get_method
from kv_src.baselines.snapKV.snapkv_128k_chunked import (
    get_snapkv128k_state, install_snapkv128k, compress_snapkv128k_cache,
)

def get_selected_forward(args):
    """SpectraKV uses the fixed Query Top-K and dynamic-tau eviction forward."""
    if args.method == "spectrakv_evict":
        from kv_src.spectrakv.skv_eviction import spectrakv_dynamic_tau_attention_forward
        return spectrakv_dynamic_tau_attention_forward
    return get_method(args.method)


def release_skv_sample_runtime(model, past_key_values):
    """解绑PHYSV3 fast closure并释放当前样本持有的GPU/CPU缓存。"""
    forward_fn = get_selected_forward(types.SimpleNamespace(method="spectrakv_evict"))
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None: raise RuntimeError("无法定位 model.model.layers，不能安全解绑 SpectraKV PHYSV3 runtime")
    for layer in layers: layer.self_attn.forward = types.MethodType(forward_fn, layer.self_attn)
    if past_key_values is not None:
        for name in ("_skv_fixed_phys_bindings", "_skv_k_cache_fa", "_skv_v_cache_fa", "_skv_dynamic_tau_state", "_skv_cache_seqlens", "_skv_capacity", "_skv_physical_len", "_skv_position_offset", "_skv_fast_runtime", "_skv_zero_update"):
            if hasattr(past_key_values, name): delattr(past_key_values, name)
        key_cache, value_cache = getattr(past_key_values, "key_cache", None), getattr(past_key_values, "value_cache", None)
        if isinstance(key_cache, list): key_cache.clear()
        if isinstance(value_cache, list): value_cache.clear()
        past_key_values._skv_dynamic_tau, past_key_values._skv_flattened = False, False
    from kv_src.spectrakv.cache import get_cache
    from kv_src.spectrakv.skv_eviction import get_chunk_state
    get_cache().clear()
    get_chunk_state().clear()


# LongBench 和 InfiniteBench 的数据集名称
LONGBENCH_DATASETS = {
    "narrativeqa", "qasper", "multifieldqa_en", "multifieldqa_zh",
    "hotpotqa", "2wikimqa", "musique", "dureader",
    "gov_report", "qmsum", "multi_news", "vcsum",
    "trec", "triviaqa", "samsum", "lsht",
    "passage_count", "passage_retrieval_en", "passage_retrieval_zh",
    "lcc", "repobench-p",
}

INFINITEBENCH_DATASETS = {
    "longbook_qa_eng", "longbook_choice_eng", "longbook_sum_eng",
    "longbook_qa_chn", "longdialogue_qa_eng",
    "math_find", "math_calc", "code_run", "code_debug",
    "kv_retrieval", "passkey", "number_string",
}

# 不需要 chat template 的数据集
NO_CHAT_DATASETS = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}


def get_data_path(
    data_dir,
    dataset,
    infinitebench_subdir="InfiniteBench",
):
    """自动检测数据集目录"""
    if dataset in LONGBENCH_DATASETS:
        return os.path.join(
            data_dir,
            "LongBench",
            dataset + ".jsonl",
        )
    elif dataset in INFINITEBENCH_DATASETS:
        return os.path.join(
            data_dir,
            infinitebench_subdir,
            dataset + ".jsonl",
        )


def get_skv_params(args):
    return {
        '_skv_use_tau': True,
        '_skv_use_sink': True,
        '_skv_use_recent': True,
        '_skv_use_heavy_cols': args.heavy_block_ratio > 0.0,
        '_skv_corr_threshold': args.corr_threshold,
        '_skv_sink_ratio': args.sink_ratio,
        '_skv_recent_ratio': args.recent_ratio,
        '_skv_local_ratio': args.local_ratio,
        '_skv_column_topk_ratio': args.column_topk_ratio,
        '_skv_tau_window': args.tau_window,
        '_skv_topk_blocks': args.topk_blocks,
    }


def get_sllm_params(args):
    return {
        '_sllm_sink_size': args.sink_size,
        '_sllm_budget_ratio': args.budget_ratio,
    }


def get_skv_absolute_ratios(args):
    """返回 SpectraKV 的绝对 block 比例及名义随机补齐比例。"""
    fixed_ratio = (
        args.sink_block_ratio
        + args.recent_block_ratio
        + args.heavy_block_ratio
        + args.query_block_ratio
    )
    tau_ratio = args.tau_block_ratio
    configured_ratio = fixed_ratio + tau_ratio
    random_ratio = args.total_block_ratio - configured_ratio
    return fixed_ratio, tau_ratio, max(0.0, random_ratio), args.total_block_ratio


def validate_skv_absolute_ratios(args):
    """启动前检查绝对 block 比例，避免运行很久后才因参数非法报错。"""
    if args.method != "spectrakv_evict":
        return

    ratio_items = {
        "total_block_ratio": args.total_block_ratio,
        "sink_block_ratio": args.sink_block_ratio,
        "recent_block_ratio": args.recent_block_ratio,
        "heavy_block_ratio": args.heavy_block_ratio,
        "query_block_ratio": args.query_block_ratio,
        "tau_block_ratio": args.tau_block_ratio,
    }

    for name, value in ratio_items.items():
        if name == "total_block_ratio":
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} 必须位于 (0, 1]，当前为 {value}")
        elif not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} 必须位于 [0, 1]，当前为 {value}")

    fixed_ratio, tau_ratio, random_ratio, total_ratio = get_skv_absolute_ratios(args)
    configured_ratio = fixed_ratio + tau_ratio

    if configured_ratio > total_ratio + 1e-9:
        raise ValueError(
            "S/R/H/Q/Tau 的绝对比例之和超过总保留比例："
            f"signals={configured_ratio:.4f}, total={total_ratio:.4f}"
        )
    if not 0.0 <= args.skv_head_floor_alpha <= 1.0:
        raise ValueError(f"skv_head_floor_alpha 必须位于 [0,1]，当前为 {args.skv_head_floor_alpha}")
    if args.tau_query_gate_lambda < 0.0:
        raise ValueError(
            "tau_query_gate_lambda 必须大于或等于 0，"
            f"当前为 {args.tau_query_gate_lambda}"
        )
    if args.skv_query_score == "w32k7" and args.skv_head_budget != "fixed":
        raise ValueError("V2先只测试fixed head budget + W32/K7 query selection，不与Adaptive-Head V1混合。")

    print(
        "  SpectraKV absolute ratios: "
        f"B={total_ratio:.3f}, "
        f"s={args.sink_block_ratio:.3f}, "
        f"r={args.recent_block_ratio:.3f}, "
        f"h={args.heavy_block_ratio:.3f}, "
        f"q={args.query_block_ratio:.3f}, "
        f"tau={tau_ratio:.3f}, "
        f"nominal_random={random_ratio:.3f}, "
        f"seed={args.random_fill_seed}, "
        f"head_budget={args.skv_head_budget}, "
        f"floor_alpha={args.skv_head_floor_alpha:.2f}, "
        f"query_score={args.skv_query_score}, "
        f"tau_query_gate_lambda={args.tau_query_gate_lambda:.2f}"
    )


def make_random_fill_sample_idx(dataset: str, sample_idx: int) -> int:
    """生成跨运行稳定的“数据集 + 样本”整数编号。"""
    dataset_id = zlib.crc32(dataset.encode("utf-8"))
    return (int(dataset_id) << 20) + int(sample_idx)


def make_output_label(args):
    """生成输出文件名中的方法标签"""
    if args.method == "full":
        return "full"
    elif args.method == "streamingllm":
        return (
            f"streamingllm-S{args.sink_size}"
            f"-B{args.budget_ratio:.2f}-FIXBUF-V6"
        )
    elif args.method == "h2o":
        return (
            f"h2o-H{args.hh_ratio:.2f}"
            f"-R{args.h2o_recent_ratio:.2f}"
            f"-W{args.h2o_score_window}-FIXBUF-V6"
        )
    elif args.method == "adakv":
        return (
            f"adakv-snapkv-W{args.adakv_window_size}"
            f"-K{args.adakv_kernel_size}"
            f"-B{args.adakv_budget_ratio:.2f}"
            f"-A{args.adakv_floor_alpha:.2f}"
            f"-GQA{args.adakv_gqa_func}"
            f"-FLAT-V1"
        )
    elif args.method == "spectrakv_evict":
        _, tau_r, random_r, _ = get_skv_absolute_ratios(args)
        return (
            f"skv_evict_B{args.total_block_ratio:.2f}"
            f"_[s{args.sink_block_ratio:.2f},r{args.recent_block_ratio:.2f}"
            f",h{args.heavy_block_ratio:.2f},q{args.query_block_ratio:.2f}"
            f",t{tau_r:.2f},rand{random_r:.2f}]"
            f"_CT{args.corr_threshold}"
            f"_TW{args.tau_window}"
            f"_RS{args.random_fill_seed}"
            + (
                f"_AHB{args.skv_head_floor_alpha:.2f}"
                if args.skv_head_budget == "adaptive"
                else ""
            )
            + (
                f"_QG{args.tau_query_gate_lambda:.2f}"
                if args.skv_query_score == "w32k7"
                else ""
            )
            + "_V5"
        )
    elif args.method == "snapkv128k":
        if args.snapkv_capacity > 0:
            return f"snapkv128k-W{args.snapkv_window_size}-C{args.snapkv_capacity}"
        return f"snapkv128k-W{args.snapkv_window_size}-B{args.snapkv_budget_ratio}"
    else:
        return args.method


def run_inference(model, tokenizer, eos_token_ids, data, max_length, max_gen,
                  prompt_format, dataset, model_name, out_path, args):
    """统一推理循环"""

    # 断点续跑
    existing = []
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    existing.append(json.loads(line))
        start_idx = 0 if args.skv_vis else len(existing)
        if start_idx > 0:
            print(f"  📂 已有 {start_idx} 条，续跑")
    else:
        start_idx = 0

    pbar = tqdm(data)

    for idx, json_obj in enumerate(pbar):
        if idx < start_idx:
            continue

        if args.skv_vis and idx != args.skv_vis_sample_idx:
            continue
        if args.skv_vis:
            from kv_src.spectrakv_vis import configure_skv_visualization
            configure_skv_visualization(
                enabled=True,
                layers=args.skv_vis_layers,
                kv_heads=args.skv_vis_kv_heads,
                output_dir=args.skv_vis_dir,
                sample_name=f"{dataset}_s{idx}",
                max_decode_steps=args.skv_vis_max_decode_steps,
                qk_percentile=args.skv_vis_qk_percentile,
                oracle_device=args.skv_vis_oracle_device,
            )

        diag_this_sample = False

        if args.qk_diag:
            diag_this_sample = (
                dataset == "kv_retrieval"
                and idx == args.qk_diag_sample_idx
            )

            # 诊断模式只运行指定的一个样本。
            if not diag_this_sample:
                continue

            from kv_src.spectrakv.qk_diagnostic import (
                configure_qk_diagnostic,
            )

            configure_qk_diagnostic(
                output_dir=args.qk_diag_dir,
                dataset=dataset,
                sample_idx=idx,
                layers=args.qk_diag_layers,
                heads=args.qk_diag_heads,
                block_size=args.block_size,
                max_decode_steps=(
                    args.qk_diag_max_decode_steps
                ),
            )

        #if idx < 20:
        #   continue
        # 构造 prompt（兼容 InfiniteBench 的 options 字段）
        if 'options' in json_obj and isinstance(json_obj['options'], list):
            opts = json_obj['options']
            if len(opts) >= 4:
                json_obj['OPTION_A'] = opts[0]
                json_obj['OPTION_B'] = opts[1]
                json_obj['OPTION_C'] = opts[2]
                json_obj['OPTION_D'] = opts[3]

            # 仿官方 get_answer()：把 answer 转换成 [text, letter]
            OPTIONS = "ABCD"
            ans = json_obj.get("answers")
            try:
                if isinstance(ans, str):
                    correct_letter = OPTIONS[opts.index(ans)]
                elif isinstance(ans, list) and len(ans) >= 1:
                    if len(ans) == 2 and ans[1] in ['A', 'B', 'C', 'D']:
                        correct_letter = ans[1]
                    else:
                        correct_letter = OPTIONS[opts.index(ans[0])]
                else:
                    correct_letter = None
            except ValueError:
                correct_letter = None
            json_obj['options'] = opts
            json_obj['correct_letter'] = correct_letter

            # 新增：code_run 需要提取 func / func_call
        if dataset == "code_run":
            find_result = re.findall(r"func_[0-9]+\(\-?[0-9]+\)", json_obj['input'])
            if find_result:
                func_call = find_result[0]
                func = func_call.split("(")[0]
                json_obj['func'] = func
                json_obj['func_call'] = func_call

            # 新增：math_find 需要提取 prefix
        if dataset == "math_find":
            find_result = re.findall(r"The .+ of", json_obj['input'])
            if find_result:
                target_number = find_result[0].lower()[:-3]
                json_obj['prefix'] = f"What is {target_number} in the following list?"

        prompt = prompt_format.format(**json_obj)
        tokenized = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]

        if len(tokenized) > max_length:
            half = int(max_length / 2)
            prompt = (tokenizer.decode(tokenized[:half], skip_special_tokens=True) +
                      tokenizer.decode(tokenized[-half:], skip_special_tokens=True))

        if dataset not in NO_CHAT_DATASETS:
            prompt = build_chat(tokenizer, prompt, model_name)

        raw_len = len(tokenizer(prompt, truncation=False).input_ids)
        input_data = tokenizer(prompt, truncation=True, max_length=args.max_length, return_tensors="pt").to("cuda")
        seq_len = input_data.input_ids.shape[-1]
        if raw_len > args.max_length:
            pbar.set_description(f"sample {idx}, len={raw_len}→{seq_len} (truncated)")
        else:
            pbar.set_description(f"sample {idx}, len={seq_len}")

        # 清空 cache
        if args.method == "spectrakv_evict":
            from kv_src.spectrakv.cache import get_cache
            get_cache().clear()
            from kv_src.spectrakv.skv_eviction import get_chunk_state
            get_chunk_state().clear()
            # 重新 patch
            forward_fn = get_selected_forward(args)
            patch_attention(model, forward_fn, get_skv_params(args))
        elif args.method == "h2o":
            # Lazy import: StreamingLLM runs must not depend on H2O helper APIs.
            from kv_src.baselines.h2o import configure_h2o

            # H2O 的 prompt-query 缓冲是逐样本状态；每个样本开始前重置。
            configure_h2o(
                model,
                score_window=args.h2o_score_window,
            )
        elif args.method == "adakv":
            from kv_src.baselines.adakv import configure_adakv

            configure_adakv(
                model,
                window_size=args.adakv_window_size,
                budget_ratio=args.adakv_budget_ratio,
                kernel_size=args.adakv_kernel_size,
                pooling=args.adakv_pooling,
                floor_alpha=args.adakv_floor_alpha,
                gqa_func=args.adakv_gqa_func,
                score_query_chunk_size=(
                    args.adakv_score_query_chunk_size
                ),
                skip_layers=args.adakv_skip_layers,
                decode_backend=args.adakv_decode_backend,
            )
        elif args.method == "snapkv128k":
            snap_state = get_snapkv128k_state()
            snap_state.clear()
            snap_state.total_seq_len_hint = seq_len

        with torch.inference_mode():
            past_key_values = DynamicCache()

            # ---- Prefill ----
            torch.cuda.synchronize()
            t_prefill = time.time()

            if args.chunk_size > 0:
                # Chunk prefill
                input_ids = input_data.input_ids  # [1, seq_len]
                total_len = input_ids.shape[1]
                chunk_sz = args.chunk_size

                for chunk_start in range(0, total_len, chunk_sz):
                    chunk_end = min(chunk_start + chunk_sz, total_len)
                    chunk_ids = input_ids[:, chunk_start:chunk_end]

                    if args.method == "snapkv128k":
                        get_snapkv128k_state().is_last_chunk = (chunk_end == total_len)
                    elif args.method == "spectrakv_evict":
                        chunk_st = get_chunk_state()
                        chunk_st.keep_q_tail = (total_len - chunk_end) < int(chunk_st.query_window_size)

                    # 最后一个 chunk 才保留 logits
                    n_logits = 1 if chunk_end == total_len else 0

                    output = model(
                        input_ids=chunk_ids,
                        past_key_values=past_key_values,
                        use_cache=True,
                        num_logits_to_keep=n_logits,
                    )

                    if chunk_end < total_len:
                        del output
                        torch.cuda.empty_cache()

                # Chunk 模式：所有 chunk 跑完后提取指纹
                if args.method == "spectrakv_evict":
                    from kv_src.spectrakv.skv_eviction import finalize_chunk_prefill, get_chunk_state
                    finalize_chunk_prefill(
                        past_key_values, get_cache(),
                        get_chunk_state(),
                        num_heads=model.config.num_attention_heads,
                        num_kv_heads=model.config.num_key_value_heads,
                        sink_ratio=args.sink_ratio,
                        recent_ratio=args.recent_ratio,
                        local_span_ratio=args.local_ratio,
                        corr_threshold=args.corr_threshold,
                        column_topk_ratio=args.column_topk_ratio,
                    )
            else:
                output = model(
                    input_ids=input_data.input_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    num_logits_to_keep=1,
                )

            # ---- Post-prefill cache construction / physical trim ----
            # 该阶段属于方法的 prefill 开销，因此 prefill 计时在下面
            # 所有缓存初始化完成后再结束。
            kv_ratio = 1.0

            if args.method == "streamingllm":
                from kv_src.baselines.streamingllm import (
                    trim_kv_cache as trim_streamingllm_cache,
                )

                # 完整 prefill 后构建固定 GPU buffer；decode 仅原地写入
                # Sink + Recent 环形缓存，不再重建整个 KV cache。
                sllm_stats = trim_streamingllm_cache(
                    past_key_values,
                    sink_size=args.sink_size,
                    budget_ratio=args.budget_ratio,
                )
                kv_ratio = float(sllm_stats["physical_ratio"])
                print(
                    "  StreamingLLM FIXBUF V6 initialized: "
                    f"sink={sllm_stats['sink_size']}, "
                    f"recent={sllm_stats['recent_size']}, "
                    f"capacity={sllm_stats['capacity']}, "
                    f"ratio={kv_ratio:.2%}"
                )
                torch.cuda.empty_cache()

            elif args.method == "spectrakv_evict":
                from kv_src.spectrakv.cache import get_cache as _get_cache
                from kv_src.spectrakv.skv_eviction import (
                    install_dynamic_tau_eviction,
                )
                past_key_values, kv_ratio = install_dynamic_tau_eviction(
                    past_key_values,
                    _get_cache(),
                    total_block_ratio=args.total_block_ratio,
                    sink_block_ratio=args.sink_block_ratio,
                    recent_block_ratio=args.recent_block_ratio,
                    heavy_block_ratio=args.heavy_block_ratio,
                    query_block_ratio=args.query_block_ratio,
                    tau_block_ratio=args.tau_block_ratio,
                    tau_window=args.tau_window,
                    tau_query_gate_lambda=args.tau_query_gate_lambda,
                    random_fill_seed=args.random_fill_seed,
                    random_fill_sample_idx=make_random_fill_sample_idx(
                        dataset, idx
                    ),
                    max_decode_tokens=max_gen,
                    head_budget_mode=args.skv_head_budget,
                    head_floor_alpha=args.skv_head_floor_alpha,
                    decode_backend=args.skv_decode_backend,
                    debug=args.dynamic_tau_debug,
                )

                # Ground-truth block diagnostic
                if (
                        dataset == "kv_retrieval"
                        and os.environ.get("SKV_BLOCK_DIAG", "0") == "1"
                ):
                    from experiments.diagnostics.block_diagnostic import (
                        diagnose_kv_retrieval_blocks,
                    )

                    diagnose_kv_retrieval_blocks(
                        tokenizer=tokenizer,
                        input_ids=input_data.input_ids[0],
                        json_obj=json_obj,
                        past_key_values=past_key_values,
                        sample_idx=idx,
                        output_dir=os.environ.get(
                            "SKV_BLOCK_DIAG_DIR",
                            "/tmp/skv_block_diag",
                        ),
                    )

                torch.cuda.empty_cache()
            elif args.method == "h2o":
                from kv_src.baselines.h2o import initialize_h2o_cache

                # 使用最后 W 个 prompt query 初始化 Heavy-Hitter 分数，
                # 然后构建固定 Heavy + Recent 环形 GPU buffer。
                h2o_stats = initialize_h2o_cache(
                    model,
                    past_key_values,
                    heavy_ratio=args.hh_ratio,
                    recent_ratio=args.h2o_recent_ratio,
                    score_window=args.h2o_score_window,
                    score_query_chunk_size=args.h2o_score_query_chunk_size,
                )
                kv_ratio = float(h2o_stats["physical_ratio"])
                print(
                    "  H2O FIXBUF V6 initialized: "
                    f"heavy={h2o_stats['heavy_size']}, "
                    f"recent={h2o_stats['recent_size']}, "
                    f"capacity={h2o_stats['capacity']}, "
                    f"score_window={h2o_stats['score_window']}, "
                    f"ratio={kv_ratio:.2%}"
                )
                torch.cuda.empty_cache()
            elif args.method == "adakv":
                from kv_src.baselines.adakv import (
                    finalize_adakv_chunk_prefill,
                )

                past_key_values, adakv_stats = (
                    finalize_adakv_chunk_prefill(
                        model,
                        past_key_values,
                        budget_ratio=args.adakv_budget_ratio,
                        window_size=args.adakv_window_size,
                        kernel_size=args.adakv_kernel_size,
                        pooling=args.adakv_pooling,
                        floor_alpha=args.adakv_floor_alpha,
                        gqa_func=args.adakv_gqa_func,
                        score_query_chunk_size=(
                            args.adakv_score_query_chunk_size
                        ),
                        skip_layers=args.adakv_skip_layers,
                        decode_backend=args.adakv_decode_backend,
                    )
                )
                kv_ratio = float(adakv_stats["physical_ratio"])
                print(
                    "  Ada-SnapKV CHUNKED V1 initialized: "
                    f"window={adakv_stats['window_size']}, "
                    f"target/head="
                    f"{adakv_stats['target_capacity_per_head']}, "
                    f"history/head(mean)="
                    f"{adakv_stats['history_budget_mean']:.1f}, "
                    f"history/head(range)="
                    f"[{adakv_stats['history_budget_min']},"
                    f"{adakv_stats['history_budget_max']}], "
                    f"backend={adakv_stats['decode_backend']}, "
                    f"ratio={kv_ratio:.2%}"
                )
                torch.cuda.empty_cache()

            elif args.method == "snapkv128k":
                kv_ratio = compress_snapkv128k_cache(
                    model, past_key_values, seq_len
                )
                compressed_len = past_key_values.key_cache[0].shape[-2]
                position_offset = seq_len - compressed_len

                def _patched_get_seq_length(self, layer_idx=0, _offset=position_offset):
                    if len(self.key_cache) <= layer_idx:
                        return 0
                    return self.key_cache[layer_idx].shape[-2] + _offset

                past_key_values.get_seq_length = types.MethodType(
                    _patched_get_seq_length, past_key_values
                )
                past_key_values._seen_tokens = seq_len
                torch.cuda.empty_cache()

            torch.cuda.synchronize()
            prefill_ms = (time.time() - t_prefill) * 1000

            # ---- Decode ----
            pred_token = output.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
            generated = [pred_token.item()]

            torch.cuda.synchronize()
            t_decode = time.time()

            for _ in range(max_gen - 1):
                if args.skv_vis:
                    from kv_src.spectrakv_vis import get_skv_visualizer
                    get_skv_visualizer().set_decode_input_token(int(pred_token.item()))
                outputs = model(
                    input_ids=pred_token,
                    past_key_values=past_key_values,
                    use_cache=True,
                    num_logits_to_keep=1,
                )
                pred_token = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
                generated.append(pred_token.item())
                if pred_token.item() in eos_token_ids:
                    break

            torch.cuda.synchronize()
            decode_ms = (time.time() - t_decode) * 1000

            if args.skv_vis:
                from kv_src.spectrakv_vis import finalize_skv_visualization
                finalize_skv_visualization()

            pred = tokenizer.decode(generated, skip_special_tokens=True)
            pred = post_process(pred, model_name)


            if diag_this_sample:
                from kv_src.spectrakv.qk_diagnostic import (
                    finalize_qk_diagnostic,
                )

                finalize_qk_diagnostic()


            gen_tokens = len(generated)
            ms_per_token = decode_ms / max(gen_tokens, 1)

            # 打印
            ref = json_obj["answers"]
            ref_str = str(ref[0]) if ref else ""
            print(f"\n  🔍Ref: {ref_str[:80]}")
            print(f"  🤖Pred: {pred[:80]}")
            print(f"  ⏱️  prefill={prefill_ms:.0f}ms, decode={decode_ms:.0f}ms "
                  f"({ms_per_token:.1f}ms/tok), gen={gen_tokens}, kv_ratio={kv_ratio:.2%}")

            # 保存
            result = {
                "sample_idx": idx,
                "pred": pred,
                "answers": json_obj["answers"],
                "all_classes": json_obj.get("all_classes"),
                "options": json_obj.get("options"),
                "correct_letter": json_obj.get("correct_letter"),
                "length": json_obj.get("length", 0),
                "input_len": seq_len,
                "gen_len": gen_tokens,
                "prefill_ms": round(prefill_ms, 2),
                "decode_ms": round(decode_ms, 2),
                "ms_per_token": round(ms_per_token, 2),
                "avg_kv_ratio": round(kv_ratio, 4),
            }

            with open(out_path, "a", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False)
                f.write("\n")

            if args.method == "spectrakv_evict": release_skv_sample_runtime(model, past_key_values)
            elif args.method == "h2o":
                from kv_src.baselines.h2o import reset_h2o_state
                reset_h2o_state(model)
            elif args.method == "adakv":
                from kv_src.baselines.adakv import reset_adakv_state
                reset_adakv_state(model)
            past_key_values = output = pred_token = input_data = None
            if "outputs" in locals(): outputs = None
            if "input_ids" in locals(): input_ids = None
            if "chunk_ids" in locals(): chunk_ids = None
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            if args.method == "spectrakv_evict": print(f"  🧹 SKV cleanup: allocated={torch.cuda.memory_allocated() / 1024**3:.2f} GiB, reserved={torch.cuda.memory_reserved() / 1024**3:.2f} GiB")


def parse_args():
    parser = argparse.ArgumentParser(description="Exp6: Baseline Accuracy Comparison")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--method", type=str, required=True,
                        choices=["full", "streamingllm", "h2o", "adakv", "spectrakv_evict", "snapkv128k"])
    parser.add_argument("--tasks", type=str, nargs="+", required=True)
    parser.add_argument("--data_dir", type=str, required=True,
                        help="数据集根目录（含 LongBench/ 和 InfiniteBench/ 子目录）")
    parser.add_argument("--infinitebench_subdir",type=str,default="InfiniteBench",help=("InfiniteBench数据及结果子目录，""例如 InfiniteBench-50samples"),)
    parser.add_argument("--num_samples", type=int, default=50)
    parser.add_argument("--max_length", type=int, default=131072)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--load_4bit", action="store_true")

    # StreamingLLM
    parser.add_argument("--sink_size", type=int, default=4)
    parser.add_argument("--budget_ratio", type=float, default=0.2)

    # SpectraKV
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--corr_threshold", type=float, default=0.8)
    parser.add_argument("--sink_ratio", type=float, default=0.02)
    parser.add_argument("--recent_ratio", type=float, default=0.02)
    parser.add_argument("--local_ratio", type=float, default=0.02)
    parser.add_argument("--column_topk_ratio", type=float, default=0.1)
    parser.add_argument("--tau_window", type=int, default=1)
    parser.add_argument("--topk_blocks", type=int, default=10)
    parser.add_argument("--chunk_size", type=int, default=0,
                        help="Chunk prefill 大小，0=正常模式，>0=分块（需对齐128）")
    parser.add_argument(
        "--total_block_ratio", type=float, default=0.20,
        help="SpectraKV 最终保留 block 占完整 block 数的比例",
    )
    parser.add_argument(
        "--sink_block_ratio", type=float, default=0.02,
        help="Sink 保留量占完整 block 数的绝对比例，例如 0.02=全部 blocks 的 2%%",
    )
    parser.add_argument(
        "--recent_block_ratio", type=float, default=0.02,
        help="Recent 保留量占完整 block 数的绝对比例",
    )
    parser.add_argument(
        "--heavy_block_ratio", type=float, default=0.00,
        help="Heavy-hitter 保留量占完整 block 数的绝对比例；正式 SpectraKV 默认为 0",
    )
    parser.add_argument(
        "--query_block_ratio", type=float, default=0.06,
        help="固定 Query Top-K 保留量占完整 block 数的绝对比例",
    )
    parser.add_argument(
        "--tau_block_ratio", type=float, default=0.10,
        help=(
            "Tau 保留量占完整 block 数的绝对比例；"
            "总保留比例中未被 S/R/H/Q/Tau 使用的部分由固定 seed 随机补齐。"
        ),
    )
    parser.add_argument(
        "--random_fill_seed", type=int, default=2026,
        help="Tau-vs-random 消融中的固定随机补齐基础 seed",
    )
    parser.add_argument(
        "--skv_static_cache", action="store_true",
        help=(
            "SpectraKV trim 后预分配 compact_len + max_gen 的固定 K/V 缓冲区，"
            "decode 时原地写入，避免 DynamicCache 逐 token 扩容。"
        ),
    )
    parser.add_argument(
        "--dynamic_tau_debug", action="store_true",
        help="打印每次跨 block 边界时的动态 tau block 替换信息。",
    )
    parser.add_argument("--skv_head_budget", choices=["fixed", "adaptive"], default="fixed", help="固定或V1自适应物理KV-head Tau预算。")
    parser.add_argument("--skv_head_floor_alpha", type=float, default=0.20, help="V1自适应head预算的保底系数。")
    parser.add_argument("--skv_decode_backend", choices=["auto", "cuda", "torch"], default="auto", help="V1变长head缓存的逐token更新后端。")
    parser.add_argument("--skv_query_score", choices=["legacy", "w32k7"], default="w32k7", help="正式 SpectraKV 默认使用末尾W个token的真实attention概率+K局部池化；legacy 仅用于兼容旧实验。")
    parser.add_argument("--skv_query_window", type=int, default=32, help="W32/K7 query scorer的末尾query token窗口。")
    parser.add_argument("--skv_query_kernel", type=int, default=7, help="W32/K7 query scorer的token局部池化核，必须为正奇数。")
    parser.add_argument("--skv_query_pooling", choices=["maxpool", "avgpool"], default="maxpool")
    parser.add_argument("--skv_query_gqa_func", choices=["mean", "max"], default="mean")
    parser.add_argument("--skv_query_chunk_size", type=int, default=8, help="query scorer计算QK时的query chunk。")
    parser.add_argument(
        "--tau_query_gate_lambda",
        type=float,
        default=0.50,
        help=(
            "方案3 Query-gated Tau 的引导强度。"
            "0.0=恢复纯频谱 Tau；"
            "0.5=默认 Query gate；"
            "数值越大，Query score 对 Tau 排名影响越强。"
        ),
    )
    parser.add_argument(
        "--qk_diag",
        action="store_true",
        help="开启QK矩阵与Decode Query可视化。",
    )
    parser.add_argument(
        "--qk_diag_sample_idx",
        type=int,
        default=8,
        help="需要诊断的样本编号，0-based。",
    )
    parser.add_argument(
        "--qk_diag_layers",
        type=int,
        nargs="+",
        default=[2],
        help="需要可视化的层，例如--qk_diag_layers 2。",
    )
    parser.add_argument(
        "--qk_diag_heads",
        type=int,
        nargs="+",
        default=[0],
        help="需要可视化的Query heads，例如--qk_diag_heads 0。",
    )
    parser.add_argument(
        "--qk_diag_dir",
        type=str,
        default="/tmp/skv_qk_diag",
        help="诊断图输出目录。",
    )
    parser.add_argument(
        "--qk_diag_max_decode_steps",
        type=int,
        default=256,
        help="最多记录多少个q_len=1 Decode steps。",
    )

    parser.add_argument(
        "--skv_vis", action="store_true",
        help="Enable multi-layer, multi-KV-head SpectraKV visualization hooks.",
    )
    parser.add_argument(
        "--skv_vis_sample_idx", type=int, default=0,
        help="0-based sample index to visualize; all other samples are skipped.",
    )
    parser.add_argument(
        "--skv_vis_layers", type=int, nargs="+", default=[24],
        help="Transformer layers to visualize, e.g. --skv_vis_layers 16 20 24 28.",
    )
    parser.add_argument(
        "--skv_vis_kv_heads", type=int, nargs="+", default=[1],
        help="Physical KV heads to visualize; layers x heads form a Cartesian product.",
    )
    parser.add_argument(
        "--skv_vis_dir", type=str, default="/tmp/spectrakv_vis",
        help="Root directory for overview PNG, NPZ, TSV and JSON outputs.",
    )
    parser.add_argument(
        "--skv_vis_max_decode_steps", type=int, default=512,
        help="Record every decode token up to this many steps.",
    )
    parser.add_argument(
        "--skv_vis_qk_percentile", type=float, default=99.0,
        help="Symmetric percentile clipping for block-level QK heatmaps.",
    )
    parser.add_argument(
        "--skv_vis_oracle_device", choices=["gpu", "cpu"], default="gpu",
        help="Where selected full-prompt K heads are retained for dense-attention Oracle.",
    )

    parser.add_argument(
        "--skv_flash_kvcache", action="store_true",
        help=(
            "SpectraKV trim 后使用 flash_attn_with_kvcache；固定容量缓存采用 "
            "[B, L, H_kv, D] 布局，并融合新 K/V 写入与 decode attention。"
        ),
    )
    parser.add_argument("--hh_ratio", type=float, default=0.1,
                        help="H2O heavy-hitter token占比")
    parser.add_argument("--h2o_recent_ratio", type=float, default=0.1,
                        help="H2O recent token占比")
    parser.add_argument("--h2o_score_window", type=int, default=32,
                        help="H2O使用最后多少个prompt query初始化heavy-hitter分数")
    parser.add_argument("--h2o_score_query_chunk_size", type=int, default=8,
                        help="H2O初始化分数时的query分块大小，较小值更省显存")
    # Ada-SnapKV
    parser.add_argument(
        "--adakv_budget_ratio",
        type=float,
        default=0.20,
        help="Ada-SnapKV final prompt KV ratio over real GQA KV heads.",
    )
    parser.add_argument(
        "--adakv_window_size",
        type=int,
        default=32,
        help="Protected observation/recent window.",
    )
    parser.add_argument(
        "--adakv_kernel_size",
        type=int,
        default=7,
        help="SnapKV pooling kernel; must be a positive odd integer.",
    )
    parser.add_argument(
        "--adakv_pooling",
        type=str,
        default="maxpool",
        choices=["maxpool", "avgpool"],
    )
    parser.add_argument(
        "--adakv_floor_alpha",
        type=float,
        default=0.20,
        help="Ada-KV safeguard coefficient alpha.",
    )
    parser.add_argument(
        "--adakv_gqa_func",
        type=str,
        default="mean",
        choices=["mean", "max"],
        help="Aggregate query heads sharing one KV head.",
    )
    parser.add_argument(
        "--adakv_score_query_chunk_size",
        type=int,
        default=8,
        help="Observation-query chunk size used during final scoring.",
    )
    parser.add_argument(
        "--adakv_skip_layers",
        type=int,
        default=0,
        help="Use uniform SnapKV allocation below this layer index.",
    )
    parser.add_argument(
        "--adakv_decode_backend",
        type=str,
        default="auto",
        choices=["auto", "cuda", "torch"],
        help=(
            "Flattened-cache append backend. auto uses official "
            "tiny_api_cuda when installed, otherwise PyTorch."
        ),
    )

    parser.add_argument("--snapkv_window_size", type=int, default=32)
    parser.add_argument("--snapkv_budget_ratio", type=float, default=0.2)
    parser.add_argument("--snapkv_kernel_size", type=int, default=5)
    parser.add_argument("--snapkv_capacity", type=int, default=2048,
                        help="SnapKV128K fixed final cache length; <=0 uses --snapkv_budget_ratio")


    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(42)
    validate_skv_absolute_ratios(args)
    if args.skv_vis:
        if args.method != "spectrakv_evict":
            raise ValueError("--skv_vis requires --method spectrakv_evict")
        if args.skv_head_budget != "fixed":
            raise ValueError("This visualization build currently requires --skv_head_budget fixed")
        if args.chunk_size <= 0:
            raise ValueError("Use --chunk_size 4096 for the visualization path")
        if args.skv_vis_max_decode_steps <= 0:
            raise ValueError("--skv_vis_max_decode_steps must be positive")

    if args.method == "streamingllm":
        if args.sink_size < 0:
            raise ValueError("--sink_size 必须 >= 0")
        if not 0.0 < args.budget_ratio <= 1.0:
            raise ValueError("--budget_ratio 必须位于 (0, 1]")

    if args.method == "adakv":
        if args.chunk_size <= 0:
            raise ValueError(
                "adakv requires --chunk_size > 0; use 4096 for 128K."
            )
        if not 0.0 < args.adakv_budget_ratio <= 1.0:
            raise ValueError(
                "--adakv_budget_ratio must be in (0, 1]."
            )
        if args.adakv_window_size <= 0:
            raise ValueError("--adakv_window_size must be > 0.")
        if (
            args.adakv_kernel_size <= 0
            or args.adakv_kernel_size % 2 == 0
        ):
            raise ValueError(
                "--adakv_kernel_size must be a positive odd integer."
            )
        if not 0.0 <= args.adakv_floor_alpha <= 1.0:
            raise ValueError(
                "--adakv_floor_alpha must be in [0, 1]."
            )
        if args.adakv_score_query_chunk_size <= 0:
            raise ValueError(
                "--adakv_score_query_chunk_size must be > 0."
            )
        if args.adakv_skip_layers < 0:
            raise ValueError("--adakv_skip_layers must be >= 0.")

    if args.method == "h2o":
        if args.hh_ratio < 0.0 or args.h2o_recent_ratio < 0.0:
            raise ValueError("H2O 的 heavy/recent 比例必须 >= 0")
        if not 0.0 < args.hh_ratio + args.h2o_recent_ratio <= 1.0:
            raise ValueError("H2O 的 heavy_ratio + recent_ratio 必须位于 (0, 1]")
        if args.h2o_score_window <= 0:
            raise ValueError("--h2o_score_window 必须 > 0")
        if args.h2o_score_query_chunk_size <= 0:
            raise ValueError("--h2o_score_query_chunk_size 必须 > 0")

    # 输出目录
    if args.output_dir is None:
        args.output_dir = str(ROOT_DIR / f"results/exp6_accuracy/{args.model_name}")
    os.makedirs(args.output_dir, exist_ok=True)

    # 加载 config
    config_dir = ROOT_DIR / "config"
    dataset2prompt = json.load(open(str(config_dir / "dataset2prompt.json")))
    dataset2maxlen = json.load(open(str(config_dir / "dataset2maxlen.json")))

    precision = "4bit" if args.load_4bit else "bf16"
    label = make_output_label(args)
    if args.skv_vis:
        label = label + "_VIS"

    print("=" * 70)
    print(f"Exp6: Baseline Accuracy Comparison")
    print(f"  模型: {args.model_name} ({precision})")
    print(f"  方法: {args.method} → {label}")
    print(f"  任务: {args.tasks}")
    print(f"  样本: {args.num_samples}")
    print("=" * 70)

    # 加载模型
    attention_backend = (
        "flash_attention_2" if args.method == "snapkv128k" else "eager"
    )
    model, tokenizer, eos_token_ids = load_model(
        args.model_path, args.load_4bit,
        attn_implementation=attention_backend,
    )
    print(f"📊 显存: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    # Monkey-patch
    forward_fn = None if args.method == "snapkv128k" else get_selected_forward(args)

    if args.method == "h2o":
        # Attention forward 由注册表提供；逐样本的 H2O 状态在
        # run_inference() 中通过 configure_h2o() 初始化。
        patch_attention(model, forward_fn, {})

    elif args.method == "snapkv128k":
        if args.chunk_size <= 0:
            raise ValueError("snapkv128k requires --chunk_size > 0, recommended 4096")
        state = get_snapkv128k_state()
        state.window_size = args.snapkv_window_size
        state.capacity = args.snapkv_capacity
        state.budget_ratio = args.snapkv_budget_ratio
        state.kernel_size = args.snapkv_kernel_size
        install_snapkv128k(model)

    else:
        if args.method == "spectrakv_evict":
            params = get_skv_params(args)
            from kv_src.spectrakv.cache import get_cache
            skv_cache = get_cache()
            skv_cache.block_size = args.block_size
            skv_cache.enabled = True
            from kv_src.spectrakv.skv_eviction import get_chunk_state
            chunk_st = get_chunk_state()
            chunk_st.enabled = (args.chunk_size > 0)
            chunk_st.block_size = args.block_size
            chunk_st.query_score_mode = args.skv_query_score
            chunk_st.query_window_size = args.skv_query_window
            chunk_st.query_kernel_size = args.skv_query_kernel
            chunk_st.query_pooling = args.skv_query_pooling
            chunk_st.query_gqa_func = args.skv_query_gqa_func
            chunk_st.query_chunk_size = args.skv_query_chunk_size
        elif args.method == "streamingllm":
            params = get_sllm_params(args)
        else:
            params = {}
        patch_attention(model, forward_fn, params)

    # 逐任务
    used_dirs = set()
    for dataset in args.tasks:
        data_path = get_data_path(
            args.data_dir,
            dataset,
            args.infinitebench_subdir,
        )
        if not os.path.exists(data_path):
            print(f"⚠️ {data_path} 不存在，跳过")
            continue

        if dataset not in dataset2prompt:
            print(f"⚠️ {dataset} 无 prompt 模板，跳过")
            continue

        print(f"\n{'=' * 50}")
        print(f"🚀 数据集: {dataset}")
        print(f"{'=' * 50}")

        data = load_data(data_path, args.num_samples)
        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen.get(dataset, 64)

        if dataset in INFINITEBENCH_DATASETS:
            sub_output_dir = os.path.join(
                args.output_dir,
                args.infinitebench_subdir,
            )
        elif dataset in LONGBENCH_DATASETS:
            sub_output_dir = os.path.join(args.output_dir, "LongBench")
        else:
            sub_output_dir = args.output_dir
        os.makedirs(sub_output_dir, exist_ok=True)
        out_path = os.path.join(sub_output_dir, f"{dataset}-{label}.jsonl")
        used_dirs.add(sub_output_dir)

        run_inference(
            model, tokenizer, eos_token_ids, data,
            args.max_length, max_gen, prompt_format,
            dataset, args.model_name, out_path, args,
        )

    print(f"\n✅ 全部完成！结果在:")
    for d in sorted(used_dirs):
        print(f"   {d}/")


if __name__ == "__main__":
    main()
