# BUILD_ID: SKV_RUNTIME_QUERY_GATED_TAU_NODIST_FAST_V6_VIS_HOOKS_20260731
"""Stable SpectraKV runtime. Experimental selection policy lives in skv_eviction.py."""

from __future__ import annotations
import os
import types
import weakref
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple
import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv
from flash_attn import flash_attn_func
try:
    from flash_attn import flash_attn_varlen_func
except ImportError:
    flash_attn_varlen_func = None
try:
    from flash_attn import flash_attn_with_kvcache
except ImportError:
    try:
        from flash_attn.flash_attn_interface import flash_attn_with_kvcache
    except ImportError:
        flash_attn_with_kvcache = None
from .cache import (
    batch_fft_cross_correlation,
    block_mean_pool,
    compute_observation_query_block_scores,
    detect_heavy_columns,
    extract_fingerprints_for_layer,
    get_cache,
)
from ..baselines.adakv import AdaKVFlattenedCache, AdaKVLayerMeta

try:
    from ..spectrakv_vis.recorder import get_skv_visualizer
except Exception:
    def get_skv_visualizer():
        return None

# Attention modules that have already received shared external RoPE tensors
# during prefill can be safely bound to the branch-free Fixed-PHYS closure
# immediately after cache installation. Weak references add no model lifetime.
_external_rope_attention_modules = weakref.WeakSet()
class ChunkPrefillState:
    """
    累积各 chunk 的 Q block means，所有 chunk 跑完后拼接成完整 Q_b。
    每层独立保存。
    """

    def __init__(self):
        self.q_block_means = {}
        self.q_tail = {}
        self.enabled = False
        self.block_size = 128
        self.query_score_mode = 'w32k7'
        self.query_window_size = 32
        self.query_kernel_size = 7
        self.query_pooling = 'maxpool'
        self.query_gqa_func = 'mean'
        self.query_chunk_size = 8
        self.keep_q_tail = True
        self.enable_heavy_cols = False

    def clear(self):
        self.q_block_means.clear()
        self.q_tail.clear()

    def add_q_blocks(self, layer_idx, q_blocks):
        """保存一个 chunk 的 Q block means（存 CPU 省显存）"""
        if layer_idx not in self.q_block_means:
            self.q_block_means[layer_idx] = []
        self.q_block_means[layer_idx].append(q_blocks.cpu())

    def get_full_q_b(self, layer_idx, device):
        """拼接所有 chunk 的 Q block means → 完整 Q_b"""
        return torch.cat(self.q_block_means[layer_idx], dim=0).to(device)

    def add_q_tail(self, layer_idx, query_states):
        """只保存最后W个post-RoPE query tokens，用于W32/K7 observation-query评分。"""
        window = int(self.query_window_size)
        current = query_states[:, :, -window:, :].detach().cpu()
        previous = self.q_tail.get(layer_idx)
        merged = current if previous is None else torch.cat((previous, current), dim=2)
        self.q_tail[layer_idx] = merged[:, :, -window:, :].contiguous()

    def get_q_tail(self, layer_idx, device):
        tail = self.q_tail.get(layer_idx)
        return None if tail is None else tail.to(device, non_blocking=True)

_chunk_state = ChunkPrefillState()

def get_chunk_state():
    return _chunk_state

@torch.no_grad()
def spectrakv_evict_attention_forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]=None, position_ids: Optional[torch.LongTensor]=None, past_key_value: Optional[Cache]=None, output_attentions: bool=False, use_cache: bool=False, cache_position: Optional[torch.LongTensor]=None, position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]]=None, **kwargs) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    bsz, q_len, _ = hidden_states.size()
    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)
    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    if position_embeddings is None:
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if past_key_value is not None:
        cache_kwargs = {'sin': sin, 'cos': cos, 'cache_position': cache_position}
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
    physical_key_states = key_states
    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)
    skv_cache = get_cache()
    chunk_state = get_chunk_state()
    if q_len > 1:
        attn_output = flash_attn_func(query_states.transpose(1, 2), key_states.transpose(1, 2), value_states.transpose(1, 2), causal=True).transpose(1, 2)
        if skv_cache.enabled:
            if chunk_state.enabled:
                chunk_state.enable_heavy_cols = bool(
                    getattr(self, '_skv_use_heavy_cols', False)
                )
                q_unpad = query_states.squeeze(0).transpose(0, 1).contiguous()
                Q_b_chunk = block_mean_pool(q_unpad, chunk_state.block_size)
                chunk_state.add_q_blocks(self.layer_idx, Q_b_chunk)
                if chunk_state.query_score_mode == 'w32k7' and chunk_state.keep_q_tail:
                    chunk_state.add_q_tail(self.layer_idx, query_states)
                del q_unpad, Q_b_chunk
            else:
                L = query_states.shape[2]
                N_blocks = (L + skv_cache.block_size - 1) // skv_cache.block_size
                if N_blocks >= 10:
                    fp = extract_fingerprints_for_layer(query_states, key_states, block_size=skv_cache.block_size, sink_ratio=self._skv_sink_ratio, recent_ratio=self._skv_recent_ratio, local_span_ratio=self._skv_local_ratio, corr_threshold=self._skv_corr_threshold, column_topk_ratio=self._skv_column_topk_ratio, enable_heavy_cols=self._skv_use_heavy_cols, enable_query_mask=chunk_state.query_score_mode != 'w32k7')
                    query_scores = None
                    if chunk_state.query_score_mode == 'w32k7':
                        query_scores = compute_observation_query_block_scores(query_states, physical_key_states, block_size=skv_cache.block_size, window_size=chunk_state.query_window_size, kernel_size=chunk_state.query_kernel_size, pooling=chunk_state.query_pooling, gqa_func=chunk_state.query_gqa_func, query_chunk_size=chunk_state.query_chunk_size)
                    visualizer = get_skv_visualizer()
                    if visualizer is not None and visualizer.watches_layer(self.layer_idx):
                        q_vis = query_states.squeeze(0).transpose(0, 1).contiguous()
                        k_vis = physical_key_states.squeeze(0).transpose(0, 1).contiguous()
                        q_blocks_vis = block_mean_pool(q_vis, skv_cache.block_size)
                        k_blocks_vis = block_mean_pool(k_vis, skv_cache.block_size)
                        visualizer.capture_prefill_layer(
                            layer_idx=self.layer_idx,
                            q_blocks=q_blocks_vis,
                            k_blocks_physical=k_blocks_vis,
                            full_prompt_k=physical_key_states,
                            num_query_heads=self.num_heads,
                            num_kv_heads=self.num_key_value_heads,
                            block_size=skv_cache.block_size,
                        )
                        del q_vis, k_vis, q_blocks_vis, k_blocks_vis
                    skv_cache.store(self.layer_idx, fp['tau_mask'], fp['heavy_cols'], fp['keep_sink'], fp['keep_recent'], fp['n_blocks'], query_mask=fp['query_mask'], corr=fp.get('corr'), query_scores=query_scores)
    else:
        attn_output = flash_attn_func(query_states.transpose(1, 2), key_states.transpose(1, 2), value_states.transpose(1, 2), causal=False).transpose(1, 2)
    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, q_len, -1)
    attn_output = self.o_proj(attn_output)
    return (attn_output, None, past_key_value)

@torch.no_grad()
def finalize_chunk_prefill(
    past_key_values,
    skv_cache,
    chunk_state,
    num_heads: int,
    num_kv_heads: int,
    sink_ratio: float = 0.02,
    recent_ratio: float = 0.02,
    local_span_ratio: float = 0.02,
    corr_threshold: float = 0.8,
    column_topk_ratio: float = 0.1,
    enable_heavy_cols: Optional[bool] = None,
):
    """Finalize chunk prefill using only signals consumed by current SKV.

    The continuous correlation and W32/K7 query scores are retained.  The
    legacy binary Tau and Query masks are not constructed.
    """
    del corr_threshold

    if enable_heavy_cols is None:
        enable_heavy_cols = bool(chunk_state.enable_heavy_cols)

    num_layers = len(past_key_values.key_cache)
    group_size = num_heads // num_kv_heads
    block_size = chunk_state.block_size

    for layer_idx in range(num_layers):
        if layer_idx not in chunk_state.q_block_means:
            continue

        device = past_key_values.key_cache[layer_idx].device
        Q_b = chunk_state.get_full_q_b(layer_idx, device)
        N = Q_b.shape[0]
        if N < 10:
            continue

        k_cache = past_key_values.key_cache[layer_idx]
        k_unpad = k_cache.squeeze(0).transpose(0, 1).contiguous()
        K_b_physical = block_mean_pool(k_unpad, block_size)
        visualizer = get_skv_visualizer()
        if visualizer is not None and visualizer.watches_layer(layer_idx):
            visualizer.capture_prefill_layer(
                layer_idx=layer_idx,
                q_blocks=Q_b,
                k_blocks_physical=K_b_physical,
                full_prompt_k=k_cache,
                num_query_heads=num_heads,
                num_kv_heads=num_kv_heads,
                block_size=block_size,
            )
        K_b = K_b_physical.repeat_interleave(group_size, dim=1)
        del k_unpad, K_b_physical

        keep_sink = (
            0 if sink_ratio <= 0.0 else max(1, int(N * sink_ratio))
        )
        keep_recent = (
            0 if recent_ratio <= 0.0 else max(1, int(N * recent_ratio))
        )
        local_span = max(2, int(N * local_span_ratio))
        local_window = local_span // 2

        corr = batch_fft_cross_correlation(
            Q_b,
            K_b,
            local_window=local_window,
            keep_sink=keep_sink,
        )

        heavy_cols = None
        if enable_heavy_cols:
            heavy_cols = detect_heavy_columns(
                Q_b,
                K_b,
                column_topk_ratio=column_topk_ratio,
                col_start_offset=keep_sink,
                col_end_offset=keep_recent,
            )

        query_scores = None
        if chunk_state.query_score_mode == 'w32k7':
            q_tail = chunk_state.get_q_tail(layer_idx, device)
            if q_tail is None:
                raise RuntimeError(
                    f'Layer {layer_idx} has no saved observation queries'
                )
            query_scores = compute_observation_query_block_scores(
                q_tail,
                k_cache,
                block_size=block_size,
                window_size=chunk_state.query_window_size,
                kernel_size=chunk_state.query_kernel_size,
                pooling=chunk_state.query_pooling,
                gqa_func=chunk_state.query_gqa_func,
                query_chunk_size=chunk_state.query_chunk_size,
            )
            del q_tail

        skv_cache.store(
            layer_idx,
            None,
            heavy_cols,
            keep_sink,
            keep_recent,
            N,
            query_mask=None,
            corr=corr,
            query_scores=query_scores,
        )
        del Q_b, K_b, corr

    torch.cuda.empty_cache()
    print(f'  Chunk prefill 指纹提取完成: {num_layers} layers')

def _make_random_fill_seed(base_seed: int, sample_idx: int) -> int:
    """为每个样本生成稳定、互不相同的随机补齐 seed。"""
    seed = int(base_seed) + int(sample_idx) * 1000003
    return seed % (2 ** 63 - 1)

@torch.no_grad()
def _fixed_seed_random_fill_blocks(selected_mask: torch.Tensor, target_blocks: int, *, base_seed: int, sample_idx: int) -> int:
    """
    用固定随机优先级把 selected_mask 精确补齐到 target_blocks。

    同一个 sample_idx + base_seed 在不同 H/Q/tau 配置中会生成同一套
    block 随机优先级；候选集合变化时，只是在同一排序中跳过已选 block。

    Returns:
        实际随机新增的 block 数量。
    """
    if selected_mask.ndim != 1 or selected_mask.dtype != torch.bool:
        raise ValueError('selected_mask 必须是一维 bool tensor')
    current = int(selected_mask.sum().item())
    need = int(target_blocks) - current
    if need < 0:
        raise RuntimeError(f'信号选择已超过总预算：已选 {current} blocks，target_blocks={target_blocks}。请检查各 reserve ratio。')
    if need == 0:
        return 0
    candidate_mask = ~selected_mask
    candidate_count = int(candidate_mask.sum().item())
    if candidate_count < need:
        raise RuntimeError(f'随机补齐候选不足：需要 {need}，只有 {candidate_count} 个候选')
    generator = torch.Generator(device='cpu')
    generator.manual_seed(_make_random_fill_seed(base_seed, sample_idx))
    random_priority = torch.rand(selected_mask.numel(), generator=generator, dtype=torch.float32, device='cpu')
    candidate_cpu = candidate_mask.detach().to('cpu')
    random_priority.masked_fill_(~candidate_cpu, float('-inf'))
    extra_cpu = torch.topk(random_priority, k=need, largest=True, sorted=False).indices
    selected_mask[extra_cpu.to(selected_mask.device)] = True
    final_count = int(selected_mask.sum().item())
    if final_count != target_blocks:
        raise RuntimeError(f'随机补齐后数量错误：期望 {target_blocks}，实际 {final_count}')
    return need

def trim_kv_cache_by_fingerprint(past_key_values, skv_cache, num_heads: int, num_kv_heads: int, tau_window: int=1, tau_query_gate_lambda: float = 0.5,budget_ratio: float=0.25, budget_start: float=0.4, sink_ratio_in_budget: float=0.1, recent_ratio_in_budget: float=0.1, heavy_hitter_reserve_ratio: float=0.15, query_aware_reserve_ratio: float=0.15, tau_reserve_ratio: Optional[float]=None, random_fill_seed: int=2026, random_fill_sample_idx: int=0, return_selection: bool=False):
    """
    根据频谱指纹物理裁剪 KV cache（跨层投票 + 统一裁剪）。

    tau_reserve_ratio:
        - None：兼容旧逻辑，除 sink/recent/heavy/query 外的剩余预算全给 tau；
        - 显式数值：tau 使用指定预算，剩余预算由固定 seed 随机 block 补齐。

    random_fill_seed + random_fill_sample_idx:
        为每个样本构造固定随机 block 排序。不同参数配置必须使用相同的
        random_fill_seed 和相同的样本编号，才能形成严格配对的 tau-vs-random 消融。
    """
    del num_heads, num_kv_heads, tau_window
    num_layers = len(past_key_values.key_cache)
    bs = skv_cache.block_size
    k_first = past_key_values.key_cache[0]
    seq_len = k_first.shape[2]
    device = k_first.device
    original_seen_tokens = past_key_values._seen_tokens
    N_blocks = (seq_len + bs - 1) // bs
    current_block = N_blocks - 1
    vote_count = torch.zeros(N_blocks, dtype=torch.float32, device=device)
    heavy_vote_count = torch.zeros(N_blocks, dtype=torch.float32, device=device)
    query_vote_count = torch.zeros(N_blocks, dtype=torch.float32, device=device)
    tau_vote_count = torch.zeros(N_blocks, dtype=torch.float32, device=device)
    for layer_idx in range(num_layers):
        if not skv_cache.has(layer_idx):
            continue
        info = skv_cache.layers[layer_idx]
        tau_mask = info['tau_mask']
        heavy_cols = info['heavy_cols']
        query_mask = info.get('query_mask')
        continuous_score = torch.zeros(N_blocks, dtype=torch.float32, device=device)
        if heavy_cols is not None:
            hc_len = min(N_blocks, heavy_cols.shape[1])
            heavy_frac = heavy_cols.float().mean(dim=0)[:hc_len]
            continuous_score[:hc_len] += heavy_frac
            heavy_vote_count[:hc_len] += heavy_frac
        if query_mask is not None:
            qm_len = min(N_blocks, query_mask.shape[1])
            query_frac = query_mask.float().mean(dim=0)[:qm_len]
            continuous_score[:qm_len] += query_frac
            query_vote_count[:qm_len] += query_frac
        if tau_mask is not None:
            tm_len = min(N_blocks, tau_mask.shape[1])
            tau_frac = tau_mask.float().mean(dim=0)[:tm_len]
            continuous_score[:tm_len] += tau_frac
            tau_vote_count[:tm_len] += tau_frac
        vote_count += continuous_score
    if N_blocks < 16:
        if return_selection:
            return (1.0, torch.arange(N_blocks, device=device), N_blocks)
        return 1.0
    if N_blocks < 256:
        t = (N_blocks - 16) / (256 - 16)
        effective_budget = budget_start - t * (budget_start - budget_ratio)
    else:
        effective_budget = budget_ratio
    target_blocks = max(1, int(N_blocks * effective_budget))
    ratios = {'sink': sink_ratio_in_budget, 'recent': recent_ratio_in_budget, 'heavy': heavy_hitter_reserve_ratio, 'query': query_aware_reserve_ratio}
    for name, ratio in ratios.items():
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f'{name} ratio 必须位于 [0, 1]，当前为 {ratio}')
    fixed_ratio = sum(ratios.values())
    if fixed_ratio > 1.0 + 1e-08:
        raise ValueError(f'sink/recent/heavy/query 配额之和超过 1：{fixed_ratio:.6f}')
    max_tau_ratio = max(0.0, 1.0 - fixed_ratio)
    if tau_reserve_ratio is None:
        tau_ratio = max_tau_ratio
    else:
        tau_ratio = float(tau_reserve_ratio)
        if tau_ratio < -1e-08 or tau_ratio > max_tau_ratio + 1e-08:
            raise ValueError(f'tau_reserve_ratio={tau_ratio} 非法；在当前固定配额下，tau 最大只能为 {max_tau_ratio:.6f}')
        tau_ratio = max(0.0, tau_ratio)
    random_ratio = max(0.0, max_tau_ratio - tau_ratio)
    sink_blocks = max(1, int(target_blocks * sink_ratio_in_budget))
    recent_blocks = max(1, int(target_blocks * recent_ratio_in_budget))
    heavy_n = int(target_blocks * heavy_hitter_reserve_ratio)
    query_n = int(target_blocks * query_aware_reserve_ratio)
    tau_n = int(target_blocks * tau_ratio)
    selected_mask = torch.zeros(N_blocks, dtype=torch.bool, device=device)
    selected_mask[:min(sink_blocks, N_blocks)] = True
    sink_added = int(selected_mask.sum().item())
    before_recent = int(selected_mask.sum().item())
    recent_start = max(0, current_block - recent_blocks + 1)
    selected_mask[recent_start:current_block + 1] = True
    recent_added = int(selected_mask.sum().item()) - before_recent

    def _pick(score, n, mask):
        """按自身 score 选 n 个未选且票数 > 0 的块，返回实际新增数量。"""
        if n <= 0:
            return 0
        before = int(mask.sum().item())
        candidate_count = int((~mask).sum().item())
        if candidate_count == 0:
            return 0
        cand = score.clone()
        cand[mask] = float('-inf')
        k = min(n, candidate_count)
        _, idx = torch.topk(cand, k=k)
        valid = idx[cand[idx] > 0]
        mask[valid] = True
        return int(mask.sum().item()) - before
    heavy_added = _pick(heavy_vote_count, heavy_n, selected_mask)
    query_added = _pick(query_vote_count, query_n, selected_mask)
    tau_added = _pick(tau_vote_count, tau_n, selected_mask)
    random_added = _fixed_seed_random_fill_blocks(selected_mask, target_blocks, base_seed=random_fill_seed, sample_idx=random_fill_sample_idx)
    block_offsets = torch.arange(bs, device=device)
    selected_blocks = selected_mask.nonzero(as_tuple=True)[0]
    if len(selected_blocks) == 0:
        print('  ⚠️ 没有选中任何 block，跳过 trim')
        return 1.0
    selected_tokens = (selected_blocks.unsqueeze(1) * bs + block_offsets.unsqueeze(0)).reshape(-1)
    selected_tokens = selected_tokens[selected_tokens < seq_len]
    selected_tokens = selected_tokens.sort().values
    for layer_idx in range(num_layers):
        past_key_values.key_cache[layer_idx] = past_key_values.key_cache[layer_idx][:, :, selected_tokens, :].contiguous()
        past_key_values.value_cache[layer_idx] = past_key_values.value_cache[layer_idx][:, :, selected_tokens, :].contiguous()
    n_kept = len(selected_tokens)
    avg_ratio = n_kept / seq_len
    trimmed_len = past_key_values.key_cache[0].shape[2]
    position_offset = original_seen_tokens - trimmed_len

    def _patched_get_seq_length(self, layer_idx=0):
        if len(self.key_cache) <= layer_idx:
            return 0
        return self.key_cache[layer_idx].shape[-2] + position_offset
    past_key_values.get_seq_length = types.MethodType(_patched_get_seq_length, past_key_values)
    past_key_values._seen_tokens = original_seen_tokens
    selected_votes = vote_count[selected_mask]
    vote_min = float(selected_votes.min().item()) if selected_votes.numel() else 0.0
    vote_max = float(selected_votes.max().item()) if selected_votes.numel() else 0.0
    print(f'  SpectraKV trim: 保留 {avg_ratio:.1%} tokens ({n_kept} / {seq_len}), {len(selected_blocks)} / {N_blocks} blocks; ratio[s={sink_ratio_in_budget:.2f},r={recent_ratio_in_budget:.2f},h={heavy_hitter_reserve_ratio:.2f},q={query_aware_reserve_ratio:.2f},t={tau_ratio:.2f},rand={random_ratio:.2f}]; added[s={sink_added},r={recent_added},h={heavy_added},q={query_added},t={tau_added},rand={random_added}]; vote_range=[{vote_min:.2f},{vote_max:.2f}], seed={_make_random_fill_seed(random_fill_seed, random_fill_sample_idx)}')
    torch.cuda.empty_cache()
    if return_selection:
        return (avg_ratio, selected_blocks, N_blocks)
    return avg_ratio
_static_skv_forward = spectrakv_evict_attention_forward


@dataclass(frozen=True)
class TauTransition:
    target_blocks: Tuple[int, ...]
    to_evict: Tuple[int, ...]
    to_load: Tuple[int, ...]
    # Fully resolved during installation. Decode performs copies only.
    copy_runs: Tuple[Tuple[int, int, int], ...] = ()
    loaded_blocks: int = 0
    changed: bool = False


@dataclass
class StaticSelection:
    blocks: Tuple[int, ...]
    target_blocks: int
    tau_block_budget: int
    sink_added: int
    recent_added: int
    heavy_added: int
    query_added: int
    random_added: int
    sink_blocks: Tuple[int, ...] = ()
    recent_blocks: Tuple[int, ...] = ()
    heavy_blocks: Tuple[int, ...] = ()
    query_blocks: Tuple[int, ...] = ()
    random_blocks: Tuple[int, ...] = ()


@dataclass
class GQAHeadTauState:
    layer_idx: int
    kv_head_idx: int
    q_head_start: int
    q_head_end: int
    static_blocks: Tuple[int, ...]
    tau_block_budget: int
    ranked_tau_lags: Tuple[int, ...]
    positive_lag_count: int
    zero_vote_fallback_blocks: int
    current_tau_blocks: Tuple[int, ...]
    tau_block_to_slot: Dict[int, int]
    tau_slot_starts: Tuple[int, ...]
    transition_plan: Dict[int, TauTransition]
    backup_block_ids: Tuple[int, ...]
    backup_block_to_row: Dict[int, int]
    backup_k: Optional[torch.Tensor]
    backup_v: Optional[torch.Tensor]
    # Adaptive flattened backend only. Fixed-PHYS always keeps this at 0.
    flat_head_start: int = 0
    update_count: int = 0
    loaded_block_count: int = 0


@dataclass
class LayerGQATauState:
    layer_idx: int
    kv_heads: Dict[int, GQAHeadTauState]


@dataclass(frozen=True)
class FixedPhysLayerBinding:
    """Per-layer constants pre-bound on the cache object for the fixed PHYS path."""

    layer_idx: int
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    cache_seqlens: torch.Tensor
    capacity: int


@dataclass
class GQADynamicTauState:
    prompt_len: int
    block_size: int
    n_prompt_blocks: int
    full_prompt_blocks: int
    max_decode_tokens: int
    num_layers: int
    num_query_heads: int
    num_kv_heads: int
    gqa_group_size: int
    tau_window: int
    tau_query_gate_lambda: float
    current_query_block: int
    last_query_block: int
    num_possible_updates: int
    dynamic_tau_enabled: bool
    next_update_position: Optional[int]
    static_selection: StaticSelection
    layers: Dict[int, LayerGQATauState]
    # Flattened tuple retained for stats/debug compatibility.
    ordered_head_states: Tuple[GQAHeadTauState, ...]
    # Decode visits only heads whose target block order/set changes at a boundary.
    transition_heads_by_query_block: Dict[int, Tuple[GQAHeadTauState, ...]]
    debug: bool = False


def _window_offsets(tau_window: int) -> Tuple[int, ...]:
    """
    Center-first expansion order.

    tau_window=1 -> (0, -1, +1)
    """
    if tau_window < 0:
        raise ValueError('tau_window must be non-negative')
    offsets: List[int] = [0]
    for distance in range(1, int(tau_window) + 1):
        offsets.extend((-distance, distance))
    return tuple(offsets)

def _build_windowed_tau_blocks(*, query_block: int, ranked_tau_lags: Sequence[int], positive_lag_count: int, count: int, static_blocks: Set[int], full_prompt_blocks: int, tau_window: int, fallback_blocks: Sequence[int]=()) -> Tuple[Tuple[int, ...], int]:
    """
    Map each lag to current_query_block-lag, then select its block window.

    For tau_window=1 and center b:
        b, b-1, b+1

    The final number of unique Tau blocks is exactly ``count``. Therefore
    the neighbourhood expansion does not multiply the cache budget.

    Returns:
        selected_blocks,
        number of selected blocks contributed by zero-vote fallback lags.
    """
    if count <= 0:
        return ((), 0)
    selected: List[int] = []
    used = set((int(x) for x in static_blocks))
    offsets = _window_offsets(tau_window)
    zero_vote_blocks = 0
    for rank, lag in enumerate(ranked_tau_lags):
        center = int(query_block) - int(lag)
        is_zero_vote = rank >= int(positive_lag_count)
        for offset in offsets:
            block_id = center + int(offset)
            if block_id < 0 or block_id >= int(full_prompt_blocks):
                continue
            if block_id in used:
                continue
            selected.append(block_id)
            used.add(block_id)
            if is_zero_vote:
                zero_vote_blocks += 1
            if len(selected) == int(count):
                return (tuple(selected), int(zero_vote_blocks))
    for block_id in fallback_blocks:
        block_id = int(block_id)
        if block_id < 0 or block_id >= int(full_prompt_blocks):
            continue
        if block_id in used:
            continue
        selected.append(block_id)
        used.add(block_id)
        if len(selected) == int(count):
            return (tuple(selected), int(zero_vote_blocks))
    raise RuntimeError(f'Unable to construct fixed GQA Tau block set: q_block={query_block}, requested={count}, got={len(selected)}')

def _build_gqa_transition_plan(
    *,
    prefill_query_block: int,
    last_query_block: int,
    initial_tau_blocks: Tuple[int, ...],
    ranked_tau_lags: Sequence[int],
    positive_lag_count: int,
    static_blocks: Tuple[int, ...],
    full_prompt_blocks: int,
    tau_window: int,
) -> Tuple[Dict[int, TauTransition], Tuple[int, ...]]:
    """Precompute target sets, slot assignment and copy runs for all updates."""
    raw_plan: Dict[int, TauTransition] = {}
    future_load_union: Set[int] = set()
    current_blocks = initial_tau_blocks
    budget = len(initial_tau_blocks)

    for query_block in range(
        int(prefill_query_block) + 1,
        int(last_query_block) + 1,
    ):
        target_blocks, _ = _build_windowed_tau_blocks(
            query_block=query_block,
            ranked_tau_lags=ranked_tau_lags,
            positive_lag_count=positive_lag_count,
            count=budget,
            static_blocks=set(static_blocks),
            full_prompt_blocks=full_prompt_blocks,
            tau_window=tau_window,
            fallback_blocks=current_blocks,
        )
        current_set = set(current_blocks)
        target_set = set(target_blocks)
        to_evict = tuple(sorted(current_set - target_set))
        to_load = tuple(
            block_id
            for block_id in target_blocks
            if block_id not in current_set
        )
        if len(to_evict) != len(to_load):
            raise RuntimeError(
                f'GQA Tau transition imbalance at q={query_block}: '
                f'evict={len(to_evict)}, load={len(to_load)}'
            )
        raw_plan[int(query_block)] = TauTransition(
            target_blocks=target_blocks,
            to_evict=to_evict,
            to_load=to_load,
            changed=(target_blocks != current_blocks),
        )
        future_load_union.update(to_load)
        current_blocks = target_blocks

    backup_block_ids = tuple(sorted(future_load_union))
    backup_block_to_row = {
        int(block_id): row
        for row, block_id in enumerate(backup_block_ids)
    }

    # Reproduce the exact old runtime slot assignment once, during install.
    current_map = {
        int(block_id): slot_idx
        for slot_idx, block_id in enumerate(initial_tau_blocks)
    }
    transition_plan: Dict[int, TauTransition] = {}

    for query_block, transition in raw_plan.items():
        free_slots = [
            current_map.pop(old_block)
            for old_block in transition.to_evict
        ]
        free_slots.sort()

        load_ops: List[Tuple[int, int, int]] = []
        for new_block, slot_idx in zip(transition.to_load, free_slots):
            backup_row = backup_block_to_row.get(int(new_block))
            if backup_row is None:
                raise RuntimeError(
                    f'GQA Tau block {new_block} is absent from backup plan'
                )
            load_ops.append(
                (int(new_block), int(slot_idx), int(backup_row))
            )
            current_map[int(new_block)] = int(slot_idx)

        transition_plan[int(query_block)] = TauTransition(
            target_blocks=transition.target_blocks,
            to_evict=transition.to_evict,
            to_load=transition.to_load,
            copy_runs=_coalesce_tau_load_ops(load_ops),
            loaded_blocks=len(transition.to_load),
            changed=transition.changed,
        )

    return transition_plan, backup_block_ids

def _blocks_to_tokens_in_order(blocks: Sequence[int], *, block_size: int, prompt_len: int, device: torch.device) -> torch.Tensor:
    token_ids: List[int] = []
    for block_id in blocks:
        block_id = int(block_id)
        start = block_id * int(block_size)
        end = min(start + int(block_size), int(prompt_len))
        if start < 0 or start >= prompt_len:
            raise RuntimeError(f'Invalid prompt block {block_id}')
        token_ids.extend(range(start, end))
    return torch.tensor(token_ids, dtype=torch.long, device=device)

def _to_pinned_cpu(tensor: torch.Tensor) -> torch.Tensor:
    cpu_tensor = tensor.detach().to(device='cpu', copy=True)
    try:
        return cpu_tensor.pin_memory()
    except RuntimeError:
        return cpu_tensor

@torch.inference_mode()
def install_dynamic_tau_runtime(past_key_values, skv_cache, *, policy, total_block_ratio: float=0.2, sink_block_ratio: float=0.02, recent_block_ratio: float=0.02, heavy_block_ratio: float=0.0, query_block_ratio: float=0.06, tau_block_ratio: float=0.10, tau_window: int=1, tau_query_gate_lambda: float=0.5, random_fill_seed: int=2026, random_fill_sample_idx: int=0, max_decode_tokens: int, debug: bool=False) -> float:
    """
    Install layer-specific, GQA-head-specific Dynamic-Tau caches.

    One physical KV head receives votes only from its corresponding query
    heads. A lag tau is mapped to current_query_block-tau and expanded to a
    center-first block window. The window is counted inside the existing Tau
    budget, so total KV capacity remains unchanged.
    """
    if flash_attn_with_kvcache is None:
        raise RuntimeError('flash_attn_with_kvcache is required')
    if max_decode_tokens <= 0:
        raise ValueError('max_decode_tokens must be positive')
    if tau_window < 0:
        raise ValueError('tau_window must be non-negative')
    if tau_query_gate_lambda < 0.0:
        raise ValueError('tau_query_gate_lambda must be non-negative')
    num_layers = len(past_key_values.key_cache)
    if num_layers <= 0:
        raise RuntimeError('Cannot install on an empty KV cache')
    first_key = past_key_values.key_cache[0]
    if first_key.ndim != 4:
        raise RuntimeError('Expected KV cache shape [B,Hkv,L,D]')
    batch_size = int(first_key.shape[0])
    num_kv_heads = int(first_key.shape[1])
    prompt_len = int(first_key.shape[2])
    first_device = first_key.device
    block_size = int(skv_cache.block_size)
    n_blocks = (prompt_len + block_size - 1) // block_size
    full_prompt_blocks = prompt_len // block_size
    if n_blocks < 16:
        raise RuntimeError(f'GQA Dynamic-Tau expects at least 16 blocks, got {n_blocks}')
    prefill_query_block = (prompt_len - 1) // block_size
    last_query_block = (prompt_len + int(max_decode_tokens) - 1) // block_size
    num_possible_updates = max(0, last_query_block - prefill_query_block)
    first_info = skv_cache.layers.get(0)
    if first_info is None or first_info.get('corr') is None:
        raise RuntimeError('Layer 0 continuous corr is missing')
    num_query_heads = int(first_info['corr'].shape[0])
    if num_query_heads % num_kv_heads != 0:
        raise RuntimeError(f'Invalid GQA geometry: query_heads={num_query_heads}, kv_heads={num_kv_heads}')
    gqa_group_size = num_query_heads // num_kv_heads
    target_n, sink_n, recent_n, heavy_n, query_n, tau_n = policy.resolve_component_counts(n_blocks=n_blocks, total_block_ratio=total_block_ratio, sink_block_ratio=sink_block_ratio, recent_block_ratio=recent_block_ratio, heavy_block_ratio=heavy_block_ratio, query_block_ratio=query_block_ratio, tau_block_ratio=tau_block_ratio)
    # Preserve the existing per-layer/per-head static random-fill layout.
    # When query_n == 0, _select_head_static_blocks skips Query Top-k but uses
    # the same head-specific sample key, so selected blocks remain identical.
    head_specific_query = bool(
        getattr(
            policy,
            'has_head_specific_query',
            lambda cache: False,
        )(skv_cache)
    )
    heavy_vote, query_vote = policy.collect_global_static_votes(
        skv_cache,
        n_blocks=n_blocks,
        device=first_device,
        use_heavy=(int(heavy_n) > 0),
        use_query=(int(query_n) > 0 and not head_specific_query),
    )
    if head_specific_query:
        static_selection = policy.select_head_static_blocks(skv_cache, n_blocks=n_blocks, device=first_device, layer_idx=0, kv_head_idx=0, heavy_vote=heavy_vote, target_blocks=target_n, sink_n=sink_n, recent_n=recent_n, heavy_n=heavy_n, query_n=query_n, tau_n=tau_n, random_fill_seed=random_fill_seed, random_fill_sample_idx=random_fill_sample_idx)
    else:
        static_selection = policy.select_common_static_blocks(n_blocks=n_blocks, device=first_device, heavy_vote=heavy_vote, query_vote=query_vote, target_blocks=target_n, sink_n=sink_n, recent_n=recent_n, heavy_n=heavy_n, query_n=query_n, tau_n=tau_n, random_fill_seed=random_fill_seed, random_fill_sample_idx=random_fill_sample_idx)
    static_blocks = tuple(sorted(static_selection.blocks))
    static_tokens = _blocks_to_tokens_in_order(static_blocks, block_size=block_size, prompt_len=prompt_len, device=first_device)
    static_token_len = int(static_tokens.numel())
    active_len = static_token_len + int(tau_n) * block_size
    capacity = active_len + int(max_decode_tokens)
    fa_k_cache: List[torch.Tensor] = []
    fa_v_cache: List[torch.Tensor] = []
    layer_states: Dict[int, LayerGQATauState] = {}
    backup_counts: List[int] = []
    positive_lag_counts: List[int] = []
    zero_vote_block_counts: List[int] = []
    initial_load_counts: List[int] = []
    any_dynamic = False
    for layer_idx in range(num_layers):
        full_k = past_key_values.key_cache[layer_idx]
        full_v = past_key_values.value_cache[layer_idx]
        if int(full_k.shape[0]) != batch_size or int(full_k.shape[1]) != num_kv_heads or int(full_k.shape[2]) != prompt_len:
            raise RuntimeError(f'Layer {layer_idx} KV shape differs from layer 0')
        layer_device = full_k.device
        head_dim = int(full_k.shape[-1])
        common_static_tokens_layer = static_tokens.to(layer_device, non_blocking=True) if layer_device != first_device else static_tokens
        k_buffer = torch.empty((batch_size, capacity, num_kv_heads, head_dim), dtype=full_k.dtype, device=layer_device)
        v_buffer = torch.empty((batch_size, capacity, num_kv_heads, head_dim), dtype=full_v.dtype, device=layer_device)
        layer_head_states: Dict[int, GQAHeadTauState] = {}
        for kv_head_idx in range(num_kv_heads):
            if head_specific_query:
                head_static = policy.select_head_static_blocks(skv_cache, n_blocks=n_blocks, device=layer_device, layer_idx=layer_idx, kv_head_idx=kv_head_idx, heavy_vote=heavy_vote, target_blocks=target_n, sink_n=sink_n, recent_n=recent_n, heavy_n=heavy_n, query_n=query_n, tau_n=tau_n, random_fill_seed=random_fill_seed, random_fill_sample_idx=random_fill_sample_idx)
                head_static_blocks = tuple(sorted(head_static.blocks))
                head_static_tokens = _blocks_to_tokens_in_order(head_static_blocks, block_size=block_size, prompt_len=prompt_len, device=layer_device)
                if int(head_static_tokens.numel()) != static_token_len:
                    raise RuntimeError(f'Layer {layer_idx}, KV head {kv_head_idx}: head-specific static token length mismatch')
            else:
                head_static = static_selection
                head_static_blocks, head_static_tokens = static_blocks, common_static_tokens_layer
            visualizer = get_skv_visualizer()
            if visualizer is not None:
                visualizer.record_static_selection(
                    layer_idx=layer_idx,
                    kv_head_idx=kv_head_idx,
                    selection=head_static,
                    n_blocks=n_blocks,
                )
            head_static_set = set(head_static_blocks)
            ranked_lags, positive_lag_count, q_head_start, q_head_end = (
                policy.rank_one_gqa_group_lags(
                    skv_cache,
                    layer_idx=layer_idx,
                    kv_head_idx=kv_head_idx,
                    num_kv_heads=num_kv_heads,
                    query_block=prefill_query_block,
                    full_prompt_blocks=full_prompt_blocks,
                    sink_n=sink_n,
                    recent_n=recent_n,
                    static_blocks=head_static_set,
                    tau_query_gate_lambda=(
                        tau_query_gate_lambda
                    ),
                    random_fill_seed=random_fill_seed,
                    random_fill_sample_idx=(
                        random_fill_sample_idx
                    ),
                )
            )
            initial_tau_blocks, zero_vote_blocks = _build_windowed_tau_blocks(query_block=prefill_query_block, ranked_tau_lags=ranked_lags, positive_lag_count=positive_lag_count, count=tau_n, static_blocks=head_static_set, full_prompt_blocks=full_prompt_blocks, tau_window=tau_window)
            if (
                os.getenv('SKV_QG_SCALE_DEBUG', '0') == '1'
                and int(layer_idx) == int(os.getenv('SKV_QG_DEBUG_LAYER', '16'))
                and int(kv_head_idx) == int(os.getenv('SKV_QG_DEBUG_HEAD', '1'))
            ):
                preview_n = max(1, int(os.getenv('SKV_QG_DEBUG_TOPK', '30')))
                print(
                    f'[QG-SELECTED] layer={layer_idx}, kv_head={kv_head_idx}, '
                    f'tau_budget={tau_n}, tau_window={tau_window}, '
                    f'blocks={list(initial_tau_blocks)[:preview_n]}',
                    flush=True,
                )
            if len(initial_tau_blocks) != tau_n:
                raise RuntimeError(f'Layer {layer_idx}, KV head {kv_head_idx}: expected {tau_n} Tau blocks, got {len(initial_tau_blocks)}')
            if num_possible_updates > 0:
                transition_plan, backup_block_ids = _build_gqa_transition_plan(prefill_query_block=prefill_query_block, last_query_block=last_query_block, initial_tau_blocks=initial_tau_blocks, ranked_tau_lags=ranked_lags, positive_lag_count=positive_lag_count, static_blocks=head_static_blocks, full_prompt_blocks=full_prompt_blocks, tau_window=tau_window)
            else:
                transition_plan = {}
                backup_block_ids = ()
            if any(t.changed for t in transition_plan.values()):
                any_dynamic = True
            tau_tokens = _blocks_to_tokens_in_order(initial_tau_blocks, block_size=block_size, prompt_len=prompt_len, device=layer_device)
            expected_tau_tokens = int(tau_n) * block_size
            if int(tau_tokens.numel()) != expected_tau_tokens:
                raise RuntimeError(f'Layer {layer_idx}, KV head {kv_head_idx}: Tau selection contains a partial prompt block')
            selected_tokens = torch.cat((head_static_tokens, tau_tokens), dim=0)
            if int(selected_tokens.numel()) != active_len:
                raise RuntimeError(f'Layer {layer_idx}, KV head {kv_head_idx}: active token count mismatch')
            compact_k = full_k[:, kv_head_idx, :, :].index_select(1, selected_tokens)
            compact_v = full_v[:, kv_head_idx, :, :].index_select(1, selected_tokens)
            k_buffer[:, :active_len, kv_head_idx, :].copy_(compact_k)
            v_buffer[:, :active_len, kv_head_idx, :].copy_(compact_v)
            backup_block_to_row = {int(block_id): row for row, block_id in enumerate(backup_block_ids)}
            if backup_block_ids:
                backup_tokens = _blocks_to_tokens_in_order(backup_block_ids, block_size=block_size, prompt_len=prompt_len, device=layer_device)
                expected_backup_tokens = len(backup_block_ids) * block_size
                if int(backup_tokens.numel()) != expected_backup_tokens:
                    raise RuntimeError(f'Layer {layer_idx}, KV head {kv_head_idx}: backup contains a partial block')
                backup_k = _to_pinned_cpu(full_k[:, kv_head_idx, :, :].index_select(1, backup_tokens))
                backup_v = _to_pinned_cpu(full_v[:, kv_head_idx, :, :].index_select(1, backup_tokens))
            else:
                backup_k = None
                backup_v = None
            tau_slot_starts = tuple((static_token_len + slot_idx * block_size for slot_idx in range(tau_n)))
            head_state = GQAHeadTauState(layer_idx=layer_idx, kv_head_idx=kv_head_idx, q_head_start=q_head_start, q_head_end=q_head_end, static_blocks=head_static_blocks, tau_block_budget=tau_n, ranked_tau_lags=ranked_lags, positive_lag_count=positive_lag_count, zero_vote_fallback_blocks=zero_vote_blocks, current_tau_blocks=initial_tau_blocks, tau_block_to_slot={int(block_id): slot_idx for slot_idx, block_id in enumerate(initial_tau_blocks)}, tau_slot_starts=tau_slot_starts, transition_plan=transition_plan, backup_block_ids=backup_block_ids, backup_block_to_row=backup_block_to_row, backup_k=backup_k, backup_v=backup_v, flat_head_start=0)
            layer_head_states[kv_head_idx] = head_state
            if visualizer is not None:
                visualizer.record_tau_install(
                    layer_idx=layer_idx,
                    kv_head_idx=kv_head_idx,
                    ranked_tau_lags=ranked_lags,
                    positive_lag_count=positive_lag_count,
                    initial_tau_blocks=initial_tau_blocks,
                    tau_block_budget=tau_n,
                    prefill_query_block=prefill_query_block,
                    full_prompt_blocks=full_prompt_blocks,
                    tau_window=tau_window,
                )
            backup_counts.append(len(backup_block_ids))
            positive_lag_counts.append(positive_lag_count)
            zero_vote_block_counts.append(zero_vote_blocks)
            initial_load_counts.extend((len(t.to_load) for t in transition_plan.values()))
        fa_k_cache.append(k_buffer)
        fa_v_cache.append(v_buffer)
        past_key_values.key_cache[layer_idx] = full_k[:, :, :0, :]
        past_key_values.value_cache[layer_idx] = full_v[:, :, :0, :]
        layer_states[layer_idx] = LayerGQATauState(layer_idx=layer_idx, kv_heads=layer_head_states)
    next_update_position = (prefill_query_block + 1) * block_size if any_dynamic else None
    ordered_head_states = tuple(
        head_state
        for layer_state in layer_states.values()
        for head_state in layer_state.kv_heads.values()
    )
    transition_head_lists: Dict[int, List[GQAHeadTauState]] = {}
    for head_state in ordered_head_states:
        for query_block, transition in head_state.transition_plan.items():
            if transition.changed:
                transition_head_lists.setdefault(int(query_block), []).append(
                    head_state
                )
    transition_heads_by_query_block = {
        query_block: tuple(heads)
        for query_block, heads in transition_head_lists.items()
    }
    state = GQADynamicTauState(
        prompt_len=prompt_len,
        block_size=block_size,
        n_prompt_blocks=n_blocks,
        full_prompt_blocks=full_prompt_blocks,
        max_decode_tokens=int(max_decode_tokens),
        num_layers=num_layers,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        gqa_group_size=gqa_group_size,
        tau_window=int(tau_window),
        tau_query_gate_lambda=float(tau_query_gate_lambda),
        current_query_block=prefill_query_block,
        last_query_block=last_query_block,
        num_possible_updates=num_possible_updates,
        dynamic_tau_enabled=any_dynamic,
        next_update_position=next_update_position,
        static_selection=static_selection,
        layers=layer_states,
        ordered_head_states=ordered_head_states,
        transition_heads_by_query_block=transition_heads_by_query_block,
        debug=bool(debug),
    )
    position_offset = prompt_len - active_len
    cache_seqlens = torch.full(
        (batch_size,),
        active_len,
        dtype=torch.int32,
        device=first_device,
    )
    past_key_values._skv_dynamic_tau = True
    past_key_values._skv_flattened = False
    past_key_values._skv_dynamic_tau_state = state
    past_key_values._skv_k_cache_fa = fa_k_cache
    past_key_values._skv_v_cache_fa = fa_v_cache
    past_key_values._skv_capacity = capacity
    past_key_values._skv_physical_len = active_len
    past_key_values._skv_position_offset = position_offset
    past_key_values._skv_cache_seqlens = cache_seqlens
    past_key_values._skv_fixed_phys_bindings = tuple(
        FixedPhysLayerBinding(
            layer_idx=layer_idx,
            k_cache=fa_k_cache[layer_idx],
            v_cache=fa_v_cache[layer_idx],
            cache_seqlens=cache_seqlens,
            capacity=int(capacity),
        )
        for layer_idx in range(num_layers)
    )
    past_key_values._skv_fast_runtime = 'fixed-phys-fast-v4-prebound'
    past_key_values._skv_zero_update = not any_dynamic
    past_key_values._seen_tokens = prompt_len

    def _logical_get_seq_length(self, layer_idx=0):
        del layer_idx
        return int(self._skv_physical_len) + int(self._skv_position_offset)
    past_key_values.get_seq_length = types.MethodType(
        _logical_get_seq_length,
        past_key_values,
    )

    # Safe pre-bind: only modules that demonstrably received shared RoPE during
    # prefill are bound. No new GPU tensor is allocated; closures capture the
    # compact buffers already owned by ``past_key_values``.
    prebound_layers = 0
    for attention_module in tuple(_external_rope_attention_modules):
        layer_idx = int(getattr(attention_module, 'layer_idx', -1))
        if 0 <= layer_idx < num_layers:
            _bind_fixed_phys_external_rope_forward(
                attention_module,
                past_key_values,
            )
            prebound_layers += 1
    past_key_values._skv_prebound_layers = int(prebound_layers)

    kv_ratio = active_len / max(prompt_len, 1)
    path = ('gqa-queryobs-dynamic' if any_dynamic else 'gqa-queryobs-zero-update') if head_specific_query else ('gqa-dynamic' if any_dynamic else 'gqa-zero-update')
    print(f'  SpectraKV GQA-Tau installed: prompt={prompt_len}, active={active_len} ({kv_ratio:.1%}), layers={num_layers}, q_heads={num_query_heads}, kv_heads={num_kv_heads}, group={gqa_group_size}, tau_window={tau_window}, query_gate_lambda={tau_query_gate_lambda:.3f}, tau_blocks/head={tau_n}, positive_lags[min={min(positive_lag_counts)},max={max(positive_lag_counts)}], zero_vote_blocks[min={min(zero_vote_block_counts)},max={max(zero_vote_block_counts)}], backup[min={min(backup_counts)},max={max(backup_counts)}], path={path}, max_updates={num_possible_updates}, prebound_layers={prebound_layers}, q_block={prefill_query_block}->{last_query_block}')
    visualizer = get_skv_visualizer()
    if visualizer is not None:
        visualizer.record_runtime_metadata(
            prompt_len=int(prompt_len),
            block_size=int(block_size),
            n_blocks=int(n_blocks),
            full_prompt_blocks=int(full_prompt_blocks),
            num_layers=int(num_layers),
            num_query_heads=int(num_query_heads),
            num_kv_heads=int(num_kv_heads),
            gqa_group_size=int(gqa_group_size),
            total_block_ratio=float(total_block_ratio),
            sink_block_ratio=float(sink_block_ratio),
            recent_block_ratio=float(recent_block_ratio),
            heavy_block_ratio=float(heavy_block_ratio),
            query_block_ratio=float(query_block_ratio),
            tau_block_ratio=float(tau_block_ratio),
            tau_window=int(tau_window),
            tau_query_gate_lambda=float(tau_query_gate_lambda),
            max_decode_tokens=int(max_decode_tokens),
            physical_ratio=float(kv_ratio),
        )
    if debug:
        debug_layers = sorted({0, num_layers // 2, num_layers - 1})
        debug_kv_heads = sorted({0, num_kv_heads - 1})
        for layer_idx in debug_layers:
            for kv_head_idx in debug_kv_heads:
                head_state = layer_states[layer_idx].kv_heads[kv_head_idx]
                loads_per_step = [len(transition.to_load) for transition in head_state.transition_plan.values()]
                print(f'    layer={layer_idx}, kv_head={kv_head_idx}, q_heads={head_state.q_head_start}-{head_state.q_head_end - 1}: tau={head_state.tau_block_budget}, positive_lags={head_state.positive_lag_count}, zero_vote_blocks={head_state.zero_vote_fallback_blocks}, initial_blocks={list(head_state.current_tau_blocks)[:15]}, lags={list(head_state.ranked_tau_lags)[:8]}, loads_per_step={loads_per_step}')
    return kv_ratio

@torch.no_grad()
def install_adaptive_head_runtime(past_key_values, skv_cache, *, policy, total_block_ratio: float=0.2, sink_block_ratio: float=0.02, recent_block_ratio: float=0.02, heavy_block_ratio: float=0.0, query_block_ratio: float=0.06, tau_block_ratio: float=0.10, tau_window: int=1, tau_query_gate_lambda: float=0.5, random_fill_seed: int=2026, random_fill_sample_idx: int=0, max_decode_tokens: int, decode_backend: str='auto', debug: bool=False):
    """Install V1 adaptive per-KV-head Tau budgets with flattened variable-length decode."""
    if flash_attn_varlen_func is None:
        raise RuntimeError('flash_attn_varlen_func is required for adaptive head budgets')
    if max_decode_tokens <= 0:
        raise ValueError('max_decode_tokens must be positive')
    if tau_window < 0:
        raise ValueError('tau_window must be non-negative')
    if tau_query_gate_lambda < 0.0:
        raise ValueError('tau_query_gate_lambda must be non-negative')
    num_layers = len(past_key_values.key_cache)
    if num_layers <= 0:
        raise RuntimeError('Cannot install on an empty KV cache')
    first_key = past_key_values.key_cache[0]
    if first_key.ndim != 4 or int(first_key.shape[0]) != 1:
        raise RuntimeError('Adaptive-head V1 expects KV cache [1,Hkv,L,D]')
    num_kv_heads, prompt_len, first_device = int(first_key.shape[1]), int(first_key.shape[2]), first_key.device
    block_size = int(skv_cache.block_size)
    n_blocks = (prompt_len + block_size - 1) // block_size
    full_prompt_blocks = prompt_len // block_size
    if n_blocks < 16:
        raise RuntimeError(f'Adaptive-head V1 expects at least 16 blocks, got {n_blocks}')
    prefill_query_block = (prompt_len - 1) // block_size
    last_query_block = (prompt_len + int(max_decode_tokens) - 1) // block_size
    num_possible_updates = max(0, last_query_block - prefill_query_block)
    first_info = skv_cache.layers.get(0)
    if first_info is None or first_info.get('corr') is None:
        raise RuntimeError('Layer 0 continuous corr is missing')
    num_query_heads = int(first_info['corr'].shape[0])
    if num_query_heads % num_kv_heads != 0:
        raise RuntimeError(f'Invalid GQA geometry: query_heads={num_query_heads}, kv_heads={num_kv_heads}')
    gqa_group_size = num_query_heads // num_kv_heads
    target_n, sink_n, recent_n, heavy_n, query_n, tau_n = policy.resolve_component_counts(n_blocks=n_blocks, total_block_ratio=total_block_ratio, sink_block_ratio=sink_block_ratio, recent_block_ratio=recent_block_ratio, heavy_block_ratio=heavy_block_ratio, query_block_ratio=query_block_ratio, tau_block_ratio=tau_block_ratio)
    heavy_vote, query_vote = policy.collect_global_static_votes(
        skv_cache,
        n_blocks=n_blocks,
        device=first_device,
        use_heavy=(int(heavy_n) > 0),
        use_query=(int(query_n) > 0),
    )
    static_selection = policy.select_common_static_blocks(
        n_blocks=n_blocks,
        device=first_device,
        heavy_vote=heavy_vote,
        query_vote=query_vote,
        target_blocks=target_n,
        sink_n=sink_n,
        recent_n=recent_n,
        heavy_n=heavy_n,
        query_n=query_n,
        tau_n=tau_n,
        random_fill_seed=random_fill_seed,
        random_fill_sample_idx=random_fill_sample_idx,
    )
    static_blocks = tuple(sorted(static_selection.blocks))
    static_set = set(static_blocks)
    static_tokens = _blocks_to_tokens_in_order(static_blocks, block_size=block_size, prompt_len=prompt_len, device=first_device)
    static_token_len = int(static_tokens.numel())
    eligible_static = sum(0 <= block_id < full_prompt_blocks for block_id in static_set)
    max_tau_per_head = full_prompt_blocks - eligible_static
    if tau_n > max_tau_per_head:
        raise RuntimeError(f'Average Tau budget {tau_n} exceeds available blocks/head {max_tau_per_head}')

    flat_k_layers: List[torch.Tensor] = []
    flat_v_layers: List[torch.Tensor] = []
    layer_meta: List[AdaKVLayerMeta] = []
    layer_states: Dict[int, LayerGQATauState] = {}
    backup_counts: List[int] = []
    positive_lag_counts: List[int] = []
    zero_vote_block_counts: List[int] = []
    all_tau_budgets: List[int] = []
    per_layer_budgets: Dict[int, List[int]] = {}
    physical_counts: List[int] = []
    any_dynamic = False

    for layer_idx in range(num_layers):
        full_k, full_v = past_key_values.key_cache[layer_idx], past_key_values.value_cache[layer_idx]
        if int(full_k.shape[0]) != 1 or int(full_k.shape[1]) != num_kv_heads or int(full_k.shape[2]) != prompt_len:
            raise RuntimeError(f'Layer {layer_idx} KV shape differs from layer 0')
        layer_device = full_k.device
        static_tokens_layer = static_tokens.to(layer_device, non_blocking=True) if layer_device != first_device else static_tokens
        tau_budgets = policy.allocate_tau_budgets(skv_cache, layer_idx=layer_idx, num_kv_heads=num_kv_heads, query_block=prefill_query_block, full_prompt_blocks=full_prompt_blocks, sink_n=sink_n, recent_n=recent_n, static_blocks=static_set, tau_query_gate_lambda=tau_query_gate_lambda, average_tau_budget=tau_n, max_tau_budget=max_tau_per_head)
        if len(tau_budgets) != num_kv_heads or sum(tau_budgets) != num_kv_heads * tau_n:
            raise RuntimeError(f'Layer {layer_idx} adaptive budget mismatch: budgets={tau_budgets}, expected_sum={num_kv_heads * tau_n}')
        per_layer_budgets[layer_idx] = [int(x) for x in tau_budgets]
        all_tau_budgets.extend(tau_budgets)
        k_parts: List[torch.Tensor] = []
        v_parts: List[torch.Tensor] = []
        head_lengths: List[int] = []
        layer_head_states: Dict[int, GQAHeadTauState] = {}

        for kv_head_idx, head_tau_n in enumerate(tau_budgets):
            ranked_lags, positive_lag_count, q_head_start, q_head_end = policy.rank_one_gqa_group_lags(skv_cache, layer_idx=layer_idx, kv_head_idx=kv_head_idx, num_kv_heads=num_kv_heads, query_block=prefill_query_block, full_prompt_blocks=full_prompt_blocks, sink_n=sink_n, recent_n=recent_n, static_blocks=static_set, tau_query_gate_lambda=tau_query_gate_lambda, random_fill_seed=random_fill_seed, random_fill_sample_idx=random_fill_sample_idx)
            initial_tau_blocks, zero_vote_blocks = _build_windowed_tau_blocks(query_block=prefill_query_block, ranked_tau_lags=ranked_lags, positive_lag_count=positive_lag_count, count=head_tau_n, static_blocks=static_set, full_prompt_blocks=full_prompt_blocks, tau_window=tau_window)
            if (
                os.getenv('SKV_QG_SCALE_DEBUG', '0') == '1'
                and int(layer_idx) == int(os.getenv('SKV_QG_DEBUG_LAYER', '16'))
                and int(kv_head_idx) == int(os.getenv('SKV_QG_DEBUG_HEAD', '1'))
            ):
                preview_n = max(1, int(os.getenv('SKV_QG_DEBUG_TOPK', '30')))
                print(
                    f'[QG-SELECTED] layer={layer_idx}, kv_head={kv_head_idx}, '
                    f'tau_budget={head_tau_n}, tau_window={tau_window}, '
                    f'blocks={list(initial_tau_blocks)[:preview_n]}',
                    flush=True,
                )
            if len(initial_tau_blocks) != head_tau_n:
                raise RuntimeError(f'Layer {layer_idx}, KV head {kv_head_idx}: expected {head_tau_n} Tau blocks, got {len(initial_tau_blocks)}')
            if num_possible_updates > 0 and head_tau_n > 0:
                transition_plan, backup_block_ids = _build_gqa_transition_plan(prefill_query_block=prefill_query_block, last_query_block=last_query_block, initial_tau_blocks=initial_tau_blocks, ranked_tau_lags=ranked_lags, positive_lag_count=positive_lag_count, static_blocks=static_blocks, full_prompt_blocks=full_prompt_blocks, tau_window=tau_window)
            else:
                transition_plan, backup_block_ids = {}, ()
            any_dynamic = any_dynamic or any(
                t.changed for t in transition_plan.values()
            )
            tau_tokens = _blocks_to_tokens_in_order(initial_tau_blocks, block_size=block_size, prompt_len=prompt_len, device=layer_device)
            if int(tau_tokens.numel()) != int(head_tau_n) * block_size:
                raise RuntimeError(f'Layer {layer_idx}, KV head {kv_head_idx}: Tau selection contains a partial prompt block')
            selected_tokens = torch.cat((static_tokens_layer, tau_tokens), dim=0)
            flat_head_start = sum(head_lengths)
            selected_k = full_k[0, kv_head_idx].index_select(0, selected_tokens).contiguous()
            selected_v = full_v[0, kv_head_idx].index_select(0, selected_tokens).contiguous()
            k_parts.append(selected_k)
            v_parts.append(selected_v)
            head_lengths.append(int(selected_k.shape[0]))
            backup_block_to_row = {int(block_id): row for row, block_id in enumerate(backup_block_ids)}
            if backup_block_ids:
                backup_tokens = _blocks_to_tokens_in_order(backup_block_ids, block_size=block_size, prompt_len=prompt_len, device=layer_device)
                if int(backup_tokens.numel()) != len(backup_block_ids) * block_size:
                    raise RuntimeError(f'Layer {layer_idx}, KV head {kv_head_idx}: backup contains a partial block')
                backup_k = _to_pinned_cpu(full_k[0, kv_head_idx].index_select(0, backup_tokens))
                backup_v = _to_pinned_cpu(full_v[0, kv_head_idx].index_select(0, backup_tokens))
            else:
                backup_k = backup_v = None
            tau_slot_starts = tuple(static_token_len + slot_idx * block_size for slot_idx in range(head_tau_n))
            layer_head_states[kv_head_idx] = GQAHeadTauState(layer_idx=layer_idx, kv_head_idx=kv_head_idx, q_head_start=q_head_start, q_head_end=q_head_end, static_blocks=static_blocks, tau_block_budget=head_tau_n, ranked_tau_lags=ranked_lags, positive_lag_count=positive_lag_count, zero_vote_fallback_blocks=zero_vote_blocks, current_tau_blocks=initial_tau_blocks, tau_block_to_slot={int(block_id): slot_idx for slot_idx, block_id in enumerate(initial_tau_blocks)}, tau_slot_starts=tau_slot_starts, transition_plan=transition_plan, backup_block_ids=backup_block_ids, backup_block_to_row=backup_block_to_row, backup_k=backup_k, backup_v=backup_v, flat_head_start=int(flat_head_start))
            backup_counts.append(len(backup_block_ids))
            positive_lag_counts.append(positive_lag_count)
            zero_vote_block_counts.append(zero_vote_blocks)

        flat_k = torch.cat(k_parts, dim=0).contiguous()
        flat_v = torch.cat(v_parts, dim=0).contiguous()
        meta = AdaKVLayerMeta.from_lengths(head_lengths, num_query_groups=gqa_group_size, device=layer_device)
        flat_k_layers.append(flat_k)
        flat_v_layers.append(flat_v)
        layer_meta.append(meta)
        physical_counts.append(sum(head_lengths))
        layer_states[layer_idx] = LayerGQATauState(layer_idx=layer_idx, kv_heads=layer_head_states)
        past_key_values.key_cache[layer_idx] = full_k[:, :, :0, :]
        past_key_values.value_cache[layer_idx] = full_v[:, :, :0, :]

    expected_full = prompt_len * num_kv_heads
    kv_ratio = float(sum(count / expected_full for count in physical_counts) / num_layers)
    cache = AdaKVFlattenedCache(key_cache=flat_k_layers, value_cache=flat_v_layers, layer_meta=layer_meta, prompt_len=prompt_len, physical_prompt_ratio=kv_ratio, decode_backend=decode_backend)
    next_update_position = (prefill_query_block + 1) * block_size if any_dynamic else None
    ordered_head_states = tuple(
        head_state
        for layer_state in layer_states.values()
        for head_state in layer_state.kv_heads.values()
    )
    transition_head_lists: Dict[int, List[GQAHeadTauState]] = {}
    for head_state in ordered_head_states:
        for query_block, transition in head_state.transition_plan.items():
            if transition.changed:
                transition_head_lists.setdefault(int(query_block), []).append(
                    head_state
                )
    transition_heads_by_query_block = {
        query_block: tuple(heads)
        for query_block, heads in transition_head_lists.items()
    }
    state = GQADynamicTauState(
        prompt_len=prompt_len,
        block_size=block_size,
        n_prompt_blocks=n_blocks,
        full_prompt_blocks=full_prompt_blocks,
        max_decode_tokens=int(max_decode_tokens),
        num_layers=num_layers,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        gqa_group_size=gqa_group_size,
        tau_window=int(tau_window),
        tau_query_gate_lambda=float(tau_query_gate_lambda),
        current_query_block=prefill_query_block,
        last_query_block=last_query_block,
        num_possible_updates=num_possible_updates,
        dynamic_tau_enabled=any_dynamic,
        next_update_position=next_update_position,
        static_selection=static_selection,
        layers=layer_states,
        ordered_head_states=ordered_head_states,
        transition_heads_by_query_block=transition_heads_by_query_block,
        debug=bool(debug),
    )
    cache._skv_dynamic_tau = True
    cache._skv_flattened = True
    cache._skv_dynamic_tau_state = state
    cache._skv_adaptive_tau_budgets = per_layer_budgets
    path = 'gqa-adaptive-dynamic' if any_dynamic else 'gqa-adaptive-zero-update'
    print(f'  SpectraKV Adaptive-Head V1 installed: prompt={prompt_len}, ratio={kv_ratio:.1%}, layers={num_layers}, q_heads={num_query_heads}, kv_heads={num_kv_heads}, group={gqa_group_size}, tau_window={tau_window}, query_gate_lambda={tau_query_gate_lambda:.3f}, tau_budget(avg)={tau_n}, tau_budget(range)=[{min(all_tau_budgets)},{max(all_tau_budgets)}], backend={cache._adakv_active_backend}, positive_lags[min={min(positive_lag_counts)},max={max(positive_lag_counts)}], backup[min={min(backup_counts)},max={max(backup_counts)}], path={path}, max_updates={num_possible_updates}, q_block={prefill_query_block}->{last_query_block}')
    if debug:
        for layer_idx in sorted({0, num_layers // 2, num_layers - 1}):
            budgets = per_layer_budgets[layer_idx]
            print(f'    layer={layer_idx}: adaptive_tau_budgets={budgets}, sum={sum(budgets)}, expected={num_kv_heads * tau_n}')
    return cache, kv_ratio

def _coalesce_tau_load_ops(
    load_ops: Sequence[Tuple[int, int, int]],
) -> Tuple[Tuple[int, int, int], ...]:
    """
    Coalesce adjacent source backup rows and adjacent destination Tau slots.

    Each input item is ``(new_block, target_slot, backup_row)``. The output is
    ``(backup_row_start, target_slot_start, num_blocks)``. This preserves the
    exact block-to-slot mapping while reducing the number of CPU->GPU copy
    calls at a Tau boundary. No staging GPU tensor is created.
    """
    if not load_ops:
        return ()

    ordered = sorted(load_ops, key=lambda item: item[1])
    runs: List[Tuple[int, int, int]] = []
    _, first_slot, first_row = ordered[0]
    row_start = int(first_row)
    slot_start = int(first_slot)
    previous_row = row_start
    previous_slot = slot_start
    count = 1

    for _, slot_idx, backup_row in ordered[1:]:
        slot_idx = int(slot_idx)
        backup_row = int(backup_row)
        if slot_idx == previous_slot + 1 and backup_row == previous_row + 1:
            count += 1
        else:
            runs.append((row_start, slot_start, count))
            row_start = backup_row
            slot_start = slot_idx
            count = 1
        previous_row = backup_row
        previous_slot = slot_idx

    runs.append((row_start, slot_start, count))
    return tuple(runs)


@torch.inference_mode()
def _apply_one_gqa_head_transition(
    past_key_values,
    *,
    head_state: GQAHeadTauState,
    query_block: int,
) -> int:
    """Apply a fully precomputed transition without Python set/dict work."""
    transition = head_state.transition_plan.get(int(query_block))
    if transition is None or not transition.changed:
        return 0

    loaded_blocks = int(transition.loaded_blocks)
    if loaded_blocks > 0:
        if head_state.backup_k is None or head_state.backup_v is None:
            raise RuntimeError(
                f'Layer {head_state.layer_idx}, KV head '
                f'{head_state.kv_head_idx}: missing backup tensors'
            )

        block_size = int(
            past_key_values._skv_dynamic_tau_state.block_size
        )
        layer_idx = int(head_state.layer_idx)
        kv_head_idx = int(head_state.kv_head_idx)

        if getattr(past_key_values, '_skv_flattened', False):
            flat_k = past_key_values.key_cache[layer_idx]
            flat_v = past_key_values.value_cache[layer_idx]
            head_start = int(head_state.flat_head_start)
            for source_row, target_slot, num_blocks in transition.copy_runs:
                source_start = source_row * block_size
                source_end = source_start + num_blocks * block_size
                target_start = head_state.tau_slot_starts[target_slot]
                target_end = target_start + num_blocks * block_size
                flat_start = head_start + target_start
                flat_end = head_start + target_end
                flat_k[flat_start:flat_end].copy_(
                    head_state.backup_k[source_start:source_end],
                    non_blocking=True,
                )
                flat_v[flat_start:flat_end].copy_(
                    head_state.backup_v[source_start:source_end],
                    non_blocking=True,
                )
        else:
            layer_k = past_key_values._skv_k_cache_fa[layer_idx]
            layer_v = past_key_values._skv_v_cache_fa[layer_idx]
            for source_row, target_slot, num_blocks in transition.copy_runs:
                source_start = source_row * block_size
                source_end = source_start + num_blocks * block_size
                target_start = head_state.tau_slot_starts[target_slot]
                target_end = target_start + num_blocks * block_size
                layer_k[:, target_start:target_end, kv_head_idx, :].copy_(
                    head_state.backup_k[:, source_start:source_end, :],
                    non_blocking=True,
                )
                layer_v[:, target_start:target_end, kv_head_idx, :].copy_(
                    head_state.backup_v[:, source_start:source_end, :],
                    non_blocking=True,
                )

    head_state.current_tau_blocks = transition.target_blocks
    head_state.update_count += 1
    head_state.loaded_block_count += loaded_blocks
    return loaded_blocks


@torch.inference_mode()
def _apply_gqa_transition(past_key_values, *, query_block: int) -> None:
    state: GQADynamicTauState = past_key_values._skv_dynamic_tau_state
    total_loaded = 0
    nonzero: Optional[Dict[str, int]] = {} if state.debug else None

    # Visit only heads whose target set/order changes at this boundary.
    changed_heads = state.transition_heads_by_query_block.get(
        int(query_block),
        (),
    )
    for head_state in changed_heads:
        loaded = _apply_one_gqa_head_transition(
            past_key_values,
            head_state=head_state,
            query_block=query_block,
        )
        total_loaded += loaded
        if nonzero is not None and loaded > 0:
            nonzero[f'L{head_state.layer_idx}H{head_state.kv_head_idx}'] = loaded

    state.current_query_block = int(query_block)
    if int(query_block) < int(state.last_query_block):
        state.next_update_position = (int(query_block) + 1) * state.block_size
    else:
        state.next_update_position = None

    if nonzero is not None:
        preview = dict(list(nonzero.items())[:24])
        print(
            f'    GQA-Tau update: q_block={query_block}, '
            f'total_loaded={total_loaded}, changed_pairs={len(nonzero)}, '
            f'preview={preview}'
        )


@torch.inference_mode()
def _maybe_update_dynamic_tau(past_key_values) -> None:
    state: GQADynamicTauState = past_key_values._skv_dynamic_tau_state
    logical_position = int(past_key_values._seen_tokens)
    next_update_position = state.next_update_position

    while next_update_position is not None and logical_position >= next_update_position:
        next_query_block = state.current_query_block + 1
        if next_query_block > state.last_query_block:
            state.next_update_position = None
            return
        _apply_gqa_transition(past_key_values, query_block=next_query_block)
        next_update_position = state.next_update_position


def _fixed_phys_compat_forward(
    self,
    *,
    hidden_states: torch.Tensor,
    position_ids: Optional[torch.LongTensor],
    past_key_value,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
):
    """Compatibility path for callers that do not provide shared RoPE tensors."""
    batch_size, query_length, _ = hidden_states.shape
    if batch_size != 1 or query_length != 1:
        raise RuntimeError(
            'Fixed-PHYS decode expects batch=1 and q_len=1, '
            f'got batch={batch_size}, q_len={query_length}'
        )

    query_states = self.q_proj(hidden_states).view(
        1, 1, self.num_heads, self.head_dim
    ).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(
        1, 1, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(
        1, 1, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)

    if position_embeddings is None:
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(
        query_states, key_states, cos, sin
    )

    layer_idx = int(self.layer_idx)
    state: GQADynamicTauState = past_key_value._skv_dynamic_tau_state
    binding = past_key_value._skv_fixed_phys_bindings[layer_idx]

    if (
        layer_idx == 0
        and state.dynamic_tau_enabled
        and state.next_update_position is not None
        and past_key_value._seen_tokens >= state.next_update_position
    ):
        _maybe_update_dynamic_tau(past_key_value)

    visualizer = get_skv_visualizer()
    if visualizer is not None:
        visualizer.record_decode_layer(
            layer_idx=layer_idx,
            query_states=query_states,
            state=state,
            logical_position=int(past_key_value._seen_tokens),
        )

    attention_output = flash_attn_with_kvcache(
        q=query_states.transpose(1, 2),
        k_cache=binding.k_cache,
        v_cache=binding.v_cache,
        k=key_states.transpose(1, 2),
        v=value_states.transpose(1, 2),
        cache_seqlens=binding.cache_seqlens,
        causal=True,
    )

    if layer_idx == 0:
        past_key_value._seen_tokens += 1
    if layer_idx == state.num_layers - 1:
        past_key_value._skv_physical_len += 1
        binding.cache_seqlens.add_(1)

    attention_output = self.o_proj(attention_output.reshape(1, 1, -1))
    return (attention_output, None, past_key_value)


def _bind_fixed_phys_external_rope_forward(self, past_key_value):
    """
    Bind one branch-free Fixed-PHYS decode closure to an attention layer.

    The formal Llama path provides shared ``position_embeddings``. Binding is
    performed once, on the first decode token of each sample. The steady-state
    closure captures the physical K/V buffers, cache lengths, projections,
    head geometry, cache object and Dynamic-Tau state directly.
    """
    layer_idx = int(self.layer_idx)
    state: GQADynamicTauState = past_key_value._skv_dynamic_tau_state
    num_layers = int(state.num_layers)
    dynamic_enabled = bool(state.dynamic_tau_enabled)
    binding = past_key_value._skv_fixed_phys_bindings[layer_idx]

    cache_obj = past_key_value
    k_cache = binding.k_cache
    v_cache = binding.v_cache
    cache_seqlens = binding.cache_seqlens
    q_proj = self.q_proj
    k_proj = self.k_proj
    v_proj = self.v_proj
    o_proj = self.o_proj
    num_heads = int(self.num_heads)
    num_kv_heads = int(self.num_key_value_heads)
    head_dim = int(self.head_dim)
    rope_apply = apply_rotary_pos_emb
    fa_kvcache = flash_attn_with_kvcache
    maybe_update = _maybe_update_dynamic_tau

    # All fast closures intentionally have no per-call validity check, no
    # cache/list lookup, no RoPE fallback branch, and no inference-mode wrapper.
    # The outer generation loop must run under torch.inference_mode().

    visualizer = get_skv_visualizer()
    if visualizer is not None and visualizer.watches_layer(layer_idx):
        def fast_forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            cache_position: Optional[torch.LongTensor] = None,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            **kwargs,
        ):
            del self, attention_mask, position_ids, past_key_value
            del output_attentions, use_cache, cache_position, kwargs
            query_states = q_proj(hidden_states).view(
                1, 1, num_heads, head_dim
            ).transpose(1, 2)
            key_states = k_proj(hidden_states).view(
                1, 1, num_kv_heads, head_dim
            ).transpose(1, 2)
            value_states = v_proj(hidden_states).view(
                1, 1, num_kv_heads, head_dim
            ).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = rope_apply(
                query_states, key_states, cos, sin
            )
            if layer_idx == 0 and dynamic_enabled:
                next_update = state.next_update_position
                if next_update is not None and cache_obj._seen_tokens >= next_update:
                    maybe_update(cache_obj)
            visualizer.record_decode_layer(
                layer_idx=layer_idx,
                query_states=query_states,
                state=state,
                logical_position=int(cache_obj._seen_tokens),
            )
            attention_output = fa_kvcache(
                q=query_states.transpose(1, 2),
                k_cache=k_cache,
                v_cache=v_cache,
                k=key_states.transpose(1, 2),
                v=value_states.transpose(1, 2),
                cache_seqlens=cache_seqlens,
                causal=True,
            )
            if layer_idx == 0:
                cache_obj._seen_tokens += 1
            if layer_idx == num_layers - 1:
                cache_obj._skv_physical_len += 1
                cache_seqlens.add_(1)
            return (o_proj(attention_output.reshape(1, 1, -1)), None, cache_obj)

        fast_forward.__name__ = f'spectrakv_fixed_phys_visual_L{layer_idx}'
        self.forward = types.MethodType(fast_forward, self)
        return fast_forward

    if num_layers == 1 and dynamic_enabled:
        def fast_forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            cache_position: Optional[torch.LongTensor] = None,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            **kwargs,
        ):
            del self, attention_mask, position_ids, past_key_value
            del output_attentions, use_cache, cache_position, kwargs
            query_states = q_proj(hidden_states).view(
                1, 1, num_heads, head_dim
            ).transpose(1, 2)
            key_states = k_proj(hidden_states).view(
                1, 1, num_kv_heads, head_dim
            ).transpose(1, 2)
            value_states = v_proj(hidden_states).view(
                1, 1, num_kv_heads, head_dim
            ).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = rope_apply(
                query_states, key_states, cos, sin
            )
            next_update = state.next_update_position
            if next_update is not None and cache_obj._seen_tokens >= next_update:
                maybe_update(cache_obj)
            attention_output = fa_kvcache(
                q=query_states.transpose(1, 2),
                k_cache=k_cache,
                v_cache=v_cache,
                k=key_states.transpose(1, 2),
                v=value_states.transpose(1, 2),
                cache_seqlens=cache_seqlens,
                causal=True,
            )
            cache_obj._seen_tokens += 1
            cache_obj._skv_physical_len += 1
            cache_seqlens.add_(1)
            return (o_proj(attention_output.reshape(1, 1, -1)), None, cache_obj)

    elif num_layers == 1:
        def fast_forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            cache_position: Optional[torch.LongTensor] = None,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            **kwargs,
        ):
            del self, attention_mask, position_ids, past_key_value
            del output_attentions, use_cache, cache_position, kwargs
            query_states = q_proj(hidden_states).view(
                1, 1, num_heads, head_dim
            ).transpose(1, 2)
            key_states = k_proj(hidden_states).view(
                1, 1, num_kv_heads, head_dim
            ).transpose(1, 2)
            value_states = v_proj(hidden_states).view(
                1, 1, num_kv_heads, head_dim
            ).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = rope_apply(
                query_states, key_states, cos, sin
            )
            attention_output = fa_kvcache(
                q=query_states.transpose(1, 2),
                k_cache=k_cache,
                v_cache=v_cache,
                k=key_states.transpose(1, 2),
                v=value_states.transpose(1, 2),
                cache_seqlens=cache_seqlens,
                causal=True,
            )
            cache_obj._seen_tokens += 1
            cache_obj._skv_physical_len += 1
            cache_seqlens.add_(1)
            return (o_proj(attention_output.reshape(1, 1, -1)), None, cache_obj)

    elif layer_idx == 0 and dynamic_enabled:
        def fast_forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            cache_position: Optional[torch.LongTensor] = None,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            **kwargs,
        ):
            del self, attention_mask, position_ids, past_key_value
            del output_attentions, use_cache, cache_position, kwargs
            query_states = q_proj(hidden_states).view(
                1, 1, num_heads, head_dim
            ).transpose(1, 2)
            key_states = k_proj(hidden_states).view(
                1, 1, num_kv_heads, head_dim
            ).transpose(1, 2)
            value_states = v_proj(hidden_states).view(
                1, 1, num_kv_heads, head_dim
            ).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = rope_apply(
                query_states, key_states, cos, sin
            )
            next_update = state.next_update_position
            if next_update is not None and cache_obj._seen_tokens >= next_update:
                maybe_update(cache_obj)
            attention_output = fa_kvcache(
                q=query_states.transpose(1, 2),
                k_cache=k_cache,
                v_cache=v_cache,
                k=key_states.transpose(1, 2),
                v=value_states.transpose(1, 2),
                cache_seqlens=cache_seqlens,
                causal=True,
            )
            cache_obj._seen_tokens += 1
            return (o_proj(attention_output.reshape(1, 1, -1)), None, cache_obj)

    elif layer_idx == 0:
        def fast_forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            cache_position: Optional[torch.LongTensor] = None,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            **kwargs,
        ):
            del self, attention_mask, position_ids, past_key_value
            del output_attentions, use_cache, cache_position, kwargs
            query_states = q_proj(hidden_states).view(
                1, 1, num_heads, head_dim
            ).transpose(1, 2)
            key_states = k_proj(hidden_states).view(
                1, 1, num_kv_heads, head_dim
            ).transpose(1, 2)
            value_states = v_proj(hidden_states).view(
                1, 1, num_kv_heads, head_dim
            ).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = rope_apply(
                query_states, key_states, cos, sin
            )
            attention_output = fa_kvcache(
                q=query_states.transpose(1, 2),
                k_cache=k_cache,
                v_cache=v_cache,
                k=key_states.transpose(1, 2),
                v=value_states.transpose(1, 2),
                cache_seqlens=cache_seqlens,
                causal=True,
            )
            cache_obj._seen_tokens += 1
            return (o_proj(attention_output.reshape(1, 1, -1)), None, cache_obj)

    elif layer_idx == num_layers - 1:
        def fast_forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            cache_position: Optional[torch.LongTensor] = None,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            **kwargs,
        ):
            del self, attention_mask, position_ids, past_key_value
            del output_attentions, use_cache, cache_position, kwargs
            query_states = q_proj(hidden_states).view(
                1, 1, num_heads, head_dim
            ).transpose(1, 2)
            key_states = k_proj(hidden_states).view(
                1, 1, num_kv_heads, head_dim
            ).transpose(1, 2)
            value_states = v_proj(hidden_states).view(
                1, 1, num_kv_heads, head_dim
            ).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = rope_apply(
                query_states, key_states, cos, sin
            )
            attention_output = fa_kvcache(
                q=query_states.transpose(1, 2),
                k_cache=k_cache,
                v_cache=v_cache,
                k=key_states.transpose(1, 2),
                v=value_states.transpose(1, 2),
                cache_seqlens=cache_seqlens,
                causal=True,
            )
            cache_obj._skv_physical_len += 1
            cache_seqlens.add_(1)
            return (o_proj(attention_output.reshape(1, 1, -1)), None, cache_obj)

    else:
        def fast_forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            cache_position: Optional[torch.LongTensor] = None,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            **kwargs,
        ):
            del self, attention_mask, position_ids, past_key_value
            del output_attentions, use_cache, cache_position, kwargs
            query_states = q_proj(hidden_states).view(
                1, 1, num_heads, head_dim
            ).transpose(1, 2)
            key_states = k_proj(hidden_states).view(
                1, 1, num_kv_heads, head_dim
            ).transpose(1, 2)
            value_states = v_proj(hidden_states).view(
                1, 1, num_kv_heads, head_dim
            ).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = rope_apply(
                query_states, key_states, cos, sin
            )
            attention_output = fa_kvcache(
                q=query_states.transpose(1, 2),
                k_cache=k_cache,
                v_cache=v_cache,
                k=key_states.transpose(1, 2),
                v=value_states.transpose(1, 2),
                cache_seqlens=cache_seqlens,
                causal=True,
            )
            return (o_proj(attention_output.reshape(1, 1, -1)), None, cache_obj)

    fast_forward.__name__ = (
        f'spectrakv_fixed_phys_fast_external_rope_L{layer_idx}'
    )
    self.forward = types.MethodType(fast_forward, self)
    return fast_forward


@torch.inference_mode()
def _spectrakv_flattened_dynamic_forward(
    self,
    hidden_states: torch.Tensor,
    position_ids: Optional[torch.LongTensor],
    past_key_value,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
):
    """Preserve the existing adaptive flattened path unchanged."""
    if flash_attn_varlen_func is None:
        raise RuntimeError('flash_attn_varlen_func is unavailable')
    batch_size, query_length, _ = hidden_states.shape
    if batch_size != 1 or query_length != 1:
        raise RuntimeError(
            'Adaptive-head flattened decode supports batch=1 and q_len=1 only'
        )

    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)
    query_states = query_states.view(
        batch_size, query_length, self.num_heads, self.head_dim
    ).transpose(1, 2)
    key_states = key_states.view(
        batch_size, query_length, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)
    value_states = value_states.view(
        batch_size, query_length, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)
    if position_embeddings is None:
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(
        query_states, key_states, cos, sin
    )

    layer_idx = int(self.layer_idx)
    state: GQADynamicTauState = past_key_value._skv_dynamic_tau_state
    if (
        layer_idx == 0
        and state.dynamic_tau_enabled
        and state.next_update_position is not None
        and int(past_key_value._seen_tokens) >= state.next_update_position
    ):
        _maybe_update_dynamic_tau(past_key_value)

    key_flat, value_flat = past_key_value.update(
        key_states, value_states, layer_idx, None
    )
    meta = past_key_value.layer_meta[layer_idx]
    num_kv_heads = int(self.num_key_value_heads)
    groups = self.num_heads // num_kv_heads
    query_packed = query_states[0, :, 0, :].reshape(
        num_kv_heads, groups, self.head_dim
    ).contiguous()
    attention_output = flash_attn_varlen_func(
        query_packed,
        key_flat.unsqueeze(1).contiguous(),
        value_flat.unsqueeze(1).contiguous(),
        meta.cu_qlen,
        meta.cu_klen,
        1,
        int(meta.max_seqlen_k),
        causal=True,
    )
    attention_output = attention_output.reshape(1, 1, self.num_heads, self.head_dim)
    attention_output = attention_output.reshape(1, 1, -1)
    attention_output = self.o_proj(attention_output)
    return (attention_output, None, past_key_value)


@torch.inference_mode()
def spectrakv_dynamic_tau_attention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    **kwargs,
):
    """
    Generic dispatcher.

    Prefill keeps the original SpectraKV implementation. After fixed-PHYS
    installation, each attention layer binds to a first/middle/last specialised
    decode forward. Modules that already received external RoPE during prefill
    are pre-bound during installation, before the first decode token.
    """
    if position_embeddings is not None:
        _external_rope_attention_modules.add(self)

    if past_key_value is None or not getattr(
        past_key_value, '_skv_dynamic_tau', False
    ):
        return _static_skv_forward(
            self,
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=False,
            use_cache=True,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )

    if hidden_states.shape[0] != 1 or hidden_states.shape[1] != 1:
        raise RuntimeError(
            'GQA Dynamic-Tau supports batch=1 and q_len=1 only, '
            f'got batch={hidden_states.shape[0]}, q_len={hidden_states.shape[1]}'
        )

    if getattr(past_key_value, '_skv_flattened', False):
        return _spectrakv_flattened_dynamic_forward(
            self,
            hidden_states=hidden_states,
            position_ids=position_ids,
            past_key_value=past_key_value,
            position_embeddings=position_embeddings,
        )

    if flash_attn_with_kvcache is None:
        raise RuntimeError('flash_attn_with_kvcache is unavailable')
    if not hasattr(past_key_value, '_skv_fixed_phys_bindings'):
        raise RuntimeError('Fixed-PHYS layer bindings are missing')

    # Modern Llama passes shared RoPE tensors to every attention layer.
    # Bind the branch-free fixed-PHYS closure only on that path. Older callers
    # remain on the compatibility implementation without changing semantics.
    if position_embeddings is None:
        return _fixed_phys_compat_forward(
            self,
            hidden_states=hidden_states,
            position_ids=position_ids,
            past_key_value=past_key_value,
            position_embeddings=position_embeddings,
        )

    fn = _bind_fixed_phys_external_rope_forward(self, past_key_value)
    return fn(
        self,
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_value=past_key_value,
        output_attentions=output_attentions,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        **kwargs,
    )

@torch.inference_mode()
def release_spectrakv_runtime(model, past_key_values=None) -> None:
    """
    释放一个样本绑定的 Fixed-PHYS / Adaptive-Head runtime。

    必须先恢复所有 attention 层的通用 dispatcher，因为 PHYSV3 的
    fast closure 会直接持有 cache_obj、K/V buffers 和 cache_seqlens。
    只删除 past_key_values 变量不足以释放这些张量。
    """

    # 1. 先替换 fast closure，断开 model -> closure -> KV cache 的引用链。
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] == "self_attn":
            module.forward = types.MethodType(
                spectrakv_dynamic_tau_attention_forward,
                module,
            )

    if past_key_values is None:
        return

    # 2. 清理 DynamicCache / flattened cache 中的标准缓存引用。
    key_cache = getattr(past_key_values, "key_cache", None)
    value_cache = getattr(past_key_values, "value_cache", None)

    if isinstance(key_cache, list):
        key_cache.clear()
    if isinstance(value_cache, list):
        value_cache.clear()

    # 3. 清理 SpectraKV 自定义引用。
    # _skv_fixed_phys_bindings、_skv_k_cache_fa 和 _skv_v_cache_fa
    # 会同时引用 compact GPU K/V buffers。
    tensor_owner_attrs = (
        "_skv_fixed_phys_bindings",
        "_skv_k_cache_fa",
        "_skv_v_cache_fa",
        "_skv_dynamic_tau_state",
        "_skv_cache_seqlens",
    )

    for attr in tensor_owner_attrs:
        if hasattr(past_key_values, attr):
            setattr(past_key_values, attr, None)
            delattr(past_key_values, attr)

    scalar_attrs = (
        "_skv_capacity",
        "_skv_physical_len",
        "_skv_position_offset",
        "_skv_fast_runtime",
        "_skv_zero_update",
        "_skv_prebound_layers",
    )

    for attr in scalar_attrs:
        if hasattr(past_key_values, attr):
            delattr(past_key_values, attr)

    past_key_values._skv_dynamic_tau = False
    past_key_values._skv_flattened = False





def get_dynamic_tau_stats(past_key_values) -> Dict[str, object]:
    state: GQADynamicTauState = past_key_values._skv_dynamic_tau_state
    per_layer: Dict[int, object] = {}
    for layer_idx, layer_state in state.layers.items():
        per_head = {}
        for kv_head_idx, head_state in layer_state.kv_heads.items():
            per_head[int(kv_head_idx)] = {'q_head_range': (int(head_state.q_head_start), int(head_state.q_head_end)), 'tau_block_budget': int(head_state.tau_block_budget), 'positive_lag_count': int(head_state.positive_lag_count), 'zero_vote_fallback_blocks': int(head_state.zero_vote_fallback_blocks), 'update_count': int(head_state.update_count), 'loaded_block_count': int(head_state.loaded_block_count), 'backup_new_blocks': len(head_state.backup_block_ids), 'current_tau_blocks': head_state.current_tau_blocks}
        per_layer[int(layer_idx)] = {'kv_heads': per_head}
    return {'dynamic_tau_enabled': bool(state.dynamic_tau_enabled), 'num_possible_updates': int(state.num_possible_updates), 'current_query_block': int(state.current_query_block), 'last_query_block': int(state.last_query_block), 'num_query_heads': int(state.num_query_heads), 'num_kv_heads': int(state.num_kv_heads), 'gqa_group_size': int(state.gqa_group_size), 'tau_window': int(state.tau_window), 'tau_query_gate_lambda': float(state.tau_query_gate_lambda), 'static_blocks': state.static_selection.blocks, 'per_layer': per_layer}
