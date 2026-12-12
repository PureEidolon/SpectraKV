# BUILD_ID: SKV_EVICTION_QUERY_GATED_TAU_NODIST_FAST_V6_VIS_HOOKS_20260731
"""SpectraKV eviction policy. Change this file for future SKV variants; runtime.py should remain stable."""

from __future__ import annotations
import os
from typing import Sequence, Tuple
import torch
from .runtime import StaticSelection, _fixed_seed_random_fill_blocks, install_adaptive_head_runtime, install_dynamic_tau_runtime
from .runtime import ChunkPrefillState, GQADynamicTauState, GQAHeadTauState, LayerGQATauState, TauTransition
from .runtime import finalize_chunk_prefill, get_chunk_state, get_dynamic_tau_stats, spectrakv_dynamic_tau_attention_forward, spectrakv_evict_attention_forward, trim_kv_cache_by_fingerprint

try:
    from ..spectrakv_vis.recorder import get_skv_visualizer
except Exception:
    def get_skv_visualizer():
        return None

def _absolute_ratio_to_count(n_blocks: int, ratio: float) -> int:
    if ratio <= 0.0:
        return 0
    return max(1, int(n_blocks * ratio))

def _pick_positive_component(score: torch.Tensor, count: int, selected_mask: torch.Tensor) -> Tuple[int, ...]:
    if count <= 0:
        return ()
    candidate_count = int((~selected_mask).sum().item())
    if candidate_count <= 0:
        return ()
    candidate_score = score.clone()
    candidate_score[selected_mask] = float('-inf')
    k = min(int(count), candidate_count)
    _, indices = torch.topk(candidate_score, k=k)
    valid = indices[candidate_score[indices] > 0]
    selected_mask[valid] = True
    return tuple((int(x) for x in valid.detach().cpu().tolist()))

def _resolve_component_counts(*, n_blocks: int, total_block_ratio: float, sink_block_ratio: float, recent_block_ratio: float, heavy_block_ratio: float, query_block_ratio: float, tau_block_ratio: float) -> Tuple[int, int, int, int, int, int]:
    target_n = max(1, int(n_blocks * total_block_ratio))
    sink_n = _absolute_ratio_to_count(n_blocks, sink_block_ratio)
    recent_n = _absolute_ratio_to_count(n_blocks, recent_block_ratio)
    heavy_n = _absolute_ratio_to_count(n_blocks, heavy_block_ratio)
    query_n = _absolute_ratio_to_count(n_blocks, query_block_ratio)
    tau_n = _absolute_ratio_to_count(n_blocks, tau_block_ratio)
    overflow = max(0, sink_n + recent_n + heavy_n + query_n + tau_n - target_n)
    reduction = min(tau_n, overflow)
    tau_n -= reduction
    overflow -= reduction
    for name in ('query', 'heavy', 'recent', 'sink'):
        if overflow <= 0:
            break
        if name == 'query':
            reduction = min(query_n, overflow)
            query_n -= reduction
        elif name == 'heavy':
            reduction = min(heavy_n, overflow)
            heavy_n -= reduction
        elif name == 'recent':
            reduction = min(recent_n, overflow)
            recent_n -= reduction
        else:
            reduction = min(sink_n, overflow)
            sink_n -= reduction
        overflow -= reduction
    if overflow > 0:
        raise RuntimeError('Component budget overflow could not be resolved')
    return (target_n, sink_n, recent_n, heavy_n, query_n, tau_n)

@torch.no_grad()
def _collect_global_static_votes(
    skv_cache,
    *,
    n_blocks: int,
    device: torch.device,
    use_heavy: bool = True,
    use_query: bool = False,
) -> Tuple[torch.Tensor | None, torch.Tensor | None]:
    """Collect only the static signals that have a non-zero budget.

    Query-gated Tau uses ``query_scores`` directly in the Tau ranker.  The
    legacy binary ``query_mask`` is therefore not materialized or scanned.
    A global query vote is built only for the legacy/common-static case where
    ``query_n > 0``; fixed-head execution normally uses head-specific
    ``query_scores`` instead.
    """
    heavy_vote = (
        torch.zeros(n_blocks, dtype=torch.float32, device=device)
        if use_heavy
        else None
    )
    query_vote = (
        torch.zeros(n_blocks, dtype=torch.float32, device=device)
        if use_query
        else None
    )

    for info in skv_cache.layers.values():
        if heavy_vote is not None:
            heavy_cols = info.get('heavy_cols')
            if heavy_cols is not None:
                length = min(n_blocks, int(heavy_cols.shape[1]))
                heavy_vote[:length] += heavy_cols[:, :length].to(
                    device=device,
                    dtype=torch.float32,
                ).mean(dim=0)

        if query_vote is not None:
            query_scores = info.get('query_scores')
            if query_scores is not None:
                length = min(n_blocks, int(query_scores.shape[1]))
                query_vote[:length] += query_scores[:, :length].to(
                    device=device,
                    dtype=torch.float32,
                ).mean(dim=0)

    return heavy_vote, query_vote

@torch.no_grad()
def _select_common_static_blocks(
    *,
    n_blocks: int,
    device: torch.device,
    heavy_vote: torch.Tensor | None,
    query_vote: torch.Tensor | None,
    target_blocks: int,
    sink_n: int,
    recent_n: int,
    heavy_n: int,
    query_n: int,
    tau_n: int,
    random_fill_seed: int,
    random_fill_sample_idx: int,
) -> StaticSelection:
    """Select one fixed static block set shared by all layers/KV heads."""
    static_target = int(target_blocks) - int(tau_n)
    if static_target < 0:
        raise RuntimeError(
            f'Negative static target: target={target_blocks}, tau={tau_n}'
        )

    selected_mask = torch.zeros(n_blocks, dtype=torch.bool, device=device)

    sink_blocks = tuple(range(0, min(sink_n, n_blocks)))
    before = int(selected_mask.sum().item())
    selected_mask[:min(sink_n, n_blocks)] = True
    sink_added = int(selected_mask.sum().item()) - before

    before = int(selected_mask.sum().item())
    recent_blocks = ()
    if recent_n > 0:
        current_block = n_blocks - 1
        recent_start = max(0, current_block - recent_n + 1)
        recent_blocks = tuple(range(recent_start, current_block + 1))
        selected_mask[recent_start:current_block + 1] = True
    recent_added = int(selected_mask.sum().item()) - before

    if heavy_n > 0:
        if heavy_vote is None:
            raise RuntimeError('heavy_n > 0 but heavy_vote is unavailable')
        heavy_blocks = _pick_positive_component(
            heavy_vote,
            heavy_n,
            selected_mask,
        )
    else:
        heavy_blocks = ()

    if query_n > 0:
        if query_vote is None:
            raise RuntimeError('query_n > 0 but query_vote is unavailable')
        query_blocks = _pick_positive_component(
            query_vote,
            query_n,
            selected_mask,
        )
    else:
        query_blocks = ()

    before_random = selected_mask.clone()
    random_added = _fixed_seed_random_fill_blocks(
        selected_mask,
        static_target,
        base_seed=random_fill_seed,
        sample_idx=random_fill_sample_idx,
    )
    random_blocks = tuple(
        int(x) for x in (selected_mask & ~before_random).nonzero(as_tuple=True)[0].detach().cpu().tolist()
    )
    blocks = tuple(
        int(x)
        for x in selected_mask.nonzero(as_tuple=True)[0].detach().cpu().tolist()
    )
    if len(blocks) != static_target:
        raise RuntimeError(
            f'Static selection size mismatch: expected={static_target}, '
            f'actual={len(blocks)}'
        )
    return StaticSelection(
        blocks=blocks,
        target_blocks=int(target_blocks),
        tau_block_budget=int(tau_n),
        sink_added=int(sink_added),
        recent_added=int(recent_added),
        heavy_added=len(heavy_blocks),
        query_added=len(query_blocks),
        random_added=int(random_added),
        sink_blocks=sink_blocks,
        recent_blocks=recent_blocks,
        heavy_blocks=heavy_blocks,
        query_blocks=query_blocks,
        random_blocks=random_blocks,
    )

@torch.no_grad()
def _rank_one_gqa_group_lags(
    skv_cache,
    *,
    layer_idx: int,
    kv_head_idx: int,
    num_kv_heads: int,
    query_block: int,
    full_prompt_blocks: int,
    sink_n: int,
    recent_n: int,
    static_blocks: Sequence[int],
    tau_query_gate_lambda: float,
    random_fill_seed: int,
    random_fill_sample_idx: int,
) -> Tuple[Tuple[int, ...], int, int, int]:
    """Rank legal lags with Query-gated spectral scores.

    The score used for ranking is

        F(tau) = S_hat(tau) * (1 + lambda_q * O_hat(tau)).

    S(tau) comes from the continuous FFT diagonal score stored by cache.py.
    cache.py divides each diagonal sum by N-tau, but applies no additional
    distance-dependent reliability weight. O(tau) is the W32/K7 Query score
    of the absolute prompt block reached by tau at the end of prefill.
    """
    del random_fill_seed
    del random_fill_sample_idx

    info = skv_cache.layers.get(int(layer_idx))
    if info is None:
        raise RuntimeError(f'Missing fingerprints for layer {layer_idx}')

    corr = info.get('corr')
    if corr is None:
        raise RuntimeError(
            f'Layer {layer_idx} has no continuous corr. '
            'Please pass corr=corr into skv_cache.store().'
        )
    if corr.ndim != 2:
        raise RuntimeError(
            f'Layer {layer_idx} corr must be [Hq, N_lag], '
            f'got {tuple(corr.shape)}'
        )

    num_query_heads = int(corr.shape[0])
    if num_query_heads % int(num_kv_heads) != 0:
        raise RuntimeError(
            f'GQA head mismatch at layer {layer_idx}: '
            f'query_heads={num_query_heads}, kv_heads={num_kv_heads}'
        )

    group_size = num_query_heads // int(num_kv_heads)
    q_head_start = int(kv_head_idx) * group_size
    q_head_end = q_head_start + group_size
    length = min(int(corr.shape[1]), int(query_block) + 1)

    # These are legality constraints, not distance weights.
    min_lag = max(1, int(recent_n))
    max_lag = min(
        length - 1,
        int(query_block) - int(sink_n),
        int(full_prompt_blocks) - 1,
    )
    if max_lag < min_lag:
        raise RuntimeError(
            'No usable Tau lag after Sink/Recent exclusion: '
            f'layer={layer_idx}, kv_head={kv_head_idx}, '
            f'query_block={query_block}, sink_n={sink_n}, '
            f'recent_n={recent_n}, valid_range=[{min_lag},{max_lag}]'
        )

    group_corr = corr[
        q_head_start:q_head_end,
        :length,
    ].to(device='cpu', dtype=torch.float32).mean(dim=0)

    eligible_lags = torch.arange(
        min_lag,
        max_lag + 1,
        dtype=torch.long,
        device='cpu',
    )
    mapped_blocks = int(query_block) - eligible_lags

    # S_raw(tau): diagonal mean correlation with no explicit distance weight.
    spectral_raw = group_corr.index_select(0, eligible_lags)
    spectral_shifted = spectral_raw - spectral_raw.min()
    spectral_max = spectral_shifted.max()
    if float(spectral_max.item()) > 0.0:
        spectral_normalized = spectral_shifted / spectral_max
    else:
        spectral_normalized = torch.zeros_like(spectral_shifted)

    # O_raw(tau): Query score of the absolute block reached by this lag.
    observation_raw = torch.zeros_like(spectral_normalized)
    observation_effective = torch.zeros_like(spectral_normalized)
    observation_normalized = torch.zeros_like(spectral_normalized)

    static_set = {int(x) for x in static_blocks}
    static_mask = torch.tensor(
        [int(block_id) in static_set for block_id in mapped_blocks.tolist()],
        dtype=torch.bool,
        device='cpu',
    )

    query_scores = info.get('query_scores')
    gate_lambda = float(tau_query_gate_lambda)
    if query_scores is not None and gate_lambda > 0.0:
        if query_scores.ndim != 2:
            raise RuntimeError(
                f'Layer {layer_idx} query_scores must be [Hkv,N], '
                f'got {tuple(query_scores.shape)}'
            )
        if int(kv_head_idx) >= int(query_scores.shape[0]):
            raise RuntimeError(
                f'Layer {layer_idx} query_scores has '
                f'{query_scores.shape[0]} KV heads, requested {kv_head_idx}'
            )

        head_query_scores = query_scores[int(kv_head_idx)].to(
            device='cpu',
            dtype=torch.float32,
        )
        if int(mapped_blocks.max().item()) >= int(head_query_scores.numel()):
            raise RuntimeError(
                f'Layer {layer_idx} query score length '
                f'{head_query_scores.numel()} is shorter than mapped block '
                f'{int(mapped_blocks.max().item())}'
            )

        observation_raw = head_query_scores.index_select(
            0,
            mapped_blocks,
        ).clamp_min(0.0)

        # Static blocks are already protected. Do not spend Query bonus on a
        # lag that will be discarded immediately by static/Tau de-duplication.
        observation_effective = observation_raw.masked_fill(static_mask, 0.0)
        observation_max = observation_effective.max()
        if float(observation_max.item()) > 0.0:
            observation_normalized = observation_effective / observation_max

    boost = 1.0 + gate_lambda * observation_normalized
    combined_scores = spectral_normalized * boost

    # This is the only sort required by the production path.
    order = torch.argsort(combined_scores, descending=True, stable=True)

    debug_enabled = os.getenv('SKV_QG_SCALE_DEBUG', '0') == '1'
    debug_layer = int(os.getenv('SKV_QG_DEBUG_LAYER', '16'))
    debug_head = int(os.getenv('SKV_QG_DEBUG_HEAD', '1'))
    debug_topk = max(1, int(os.getenv('SKV_QG_DEBUG_TOPK', '30')))

    if (
        debug_enabled
        and int(layer_idx) == debug_layer
        and int(kv_head_idx) == debug_head
    ):
        # The two additional full sorts are useful only for diagnostics.
        spectral_order = torch.argsort(
            spectral_normalized,
            descending=True,
            stable=True,
        )
        observation_order = torch.argsort(
            observation_normalized,
            descending=True,
            stable=True,
        )

        def _distribution(name: str, values: torch.Tensor) -> None:
            values = values.detach().float().cpu()
            quantiles = torch.quantile(
                values,
                torch.tensor(
                    [0.00, 0.50, 0.90, 0.95, 0.99, 1.00],
                    dtype=torch.float32,
                ),
            )
            print(
                f'[QG-DIST] {name}: '
                f'min={quantiles[0].item():.6e}, '
                f'p50={quantiles[1].item():.6e}, '
                f'p90={quantiles[2].item():.6e}, '
                f'p95={quantiles[3].item():.6e}, '
                f'p99={quantiles[4].item():.6e}, '
                f'max={quantiles[5].item():.6e}',
                flush=True,
            )

        spectral_rank = torch.empty_like(spectral_order)
        spectral_rank[spectral_order] = torch.arange(
            1,
            int(spectral_order.numel()) + 1,
            dtype=torch.long,
        )
        final_rank = torch.empty_like(order)
        final_rank[order] = torch.arange(
            1,
            int(order.numel()) + 1,
            dtype=torch.long,
        )

        print('', flush=True)
        print('=' * 142, flush=True)
        print(
            '[QG-SCALE] '
            f'layer={layer_idx}, kv_head={kv_head_idx}, '
            f'query_heads={q_head_start}-{q_head_end - 1}, '
            f'query_block={query_block}, lambda={gate_lambda:.3f}',
            flush=True,
        )
        print(
            '[QG-SCALE] '
            f'eligible_tau=[{min_lag},{max_lag}], '
            f'count={eligible_lags.numel()}, '
            'explicit_tau_distance_weight=False, '
            'diagonal_pair_mean=True',
            flush=True,
        )

        _distribution('S_raw', spectral_raw)
        _distribution('S_hat', spectral_normalized)
        _distribution('O_raw', observation_raw)
        _distribution('O_effective', observation_effective)
        _distribution('O_hat', observation_normalized)
        _distribution('boost', boost)
        _distribution('F', combined_scores)

        def _print_table(title: str, ranked_indices: torch.Tensor) -> None:
            print('', flush=True)
            print(f'[{title}]', flush=True)
            print(
                'rank  tau  block  pairs   S_raw       S_hat   '
                'O_raw       O_hat  boost      F     S_rank F_rank delta static',
                flush=True,
            )
            print('-' * 142, flush=True)
            topk = min(debug_topk, int(ranked_indices.numel()))
            for rank_idx in range(topk):
                candidate_idx = int(ranked_indices[rank_idx].item())
                tau_value = int(eligible_lags[candidate_idx].item())
                block_value = int(mapped_blocks[candidate_idx].item())
                pair_count = max(1, int(length) - tau_value)
                s_rank = int(spectral_rank[candidate_idx].item())
                f_rank = int(final_rank[candidate_idx].item())
                delta = s_rank - f_rank
                print(
                    f'{rank_idx + 1:4d} '
                    f'{tau_value:4d} '
                    f'{block_value:6d} '
                    f'{pair_count:5d} '
                    f'{float(spectral_raw[candidate_idx]):11.4e} '
                    f'{float(spectral_normalized[candidate_idx]):7.4f} '
                    f'{float(observation_raw[candidate_idx]):11.4e} '
                    f'{float(observation_normalized[candidate_idx]):7.4f} '
                    f'{float(boost[candidate_idx]):6.3f} '
                    f'{float(combined_scores[candidate_idx]):7.4f} '
                    f'{s_rank:6d} '
                    f'{f_rank:6d} '
                    f'{delta:+5d} '
                    f'{str(bool(static_mask[candidate_idx])):>6s}',
                    flush=True,
                )

        _print_table('QG-TOP-F', order)
        _print_table('QG-TOP-S', spectral_order)
        _print_table('QG-TOP-O', observation_order)
        print('=' * 142, flush=True)
        print('', flush=True)

    visualizer = get_skv_visualizer()
    if visualizer is not None:
        visualizer.record_tau_scores(
            layer_idx=layer_idx,
            kv_head_idx=kv_head_idx,
            query_block=query_block,
            q_head_start=q_head_start,
            q_head_end=q_head_end,
            eligible_lags=eligible_lags,
            mapped_blocks=mapped_blocks,
            spectral_raw=spectral_raw,
            spectral_normalized=spectral_normalized,
            observation_raw=observation_raw,
            observation_normalized=observation_normalized,
            combined_scores=combined_scores,
            order=order,
            tau_query_gate_lambda=gate_lambda,
        )

    ranked_lags_tensor = eligible_lags.index_select(0, order)
    ranked_scores = combined_scores.index_select(0, order)
    ranked_lags = tuple(int(x) for x in ranked_lags_tensor.tolist())
    positive_lag_count = int((ranked_scores > 0.0).sum().item())

    if not ranked_lags:
        raise RuntimeError(
            f'No usable lag for layer={layer_idx}, kv_head={kv_head_idx}'
        )

    return ranked_lags, positive_lag_count, q_head_start, q_head_end

def _has_head_specific_query(skv_cache) -> bool:
    return any(info.get('query_scores') is not None for info in skv_cache.layers.values())

@torch.no_grad()
def _select_head_static_blocks(
    skv_cache,
    *,
    n_blocks: int,
    device: torch.device,
    layer_idx: int,
    kv_head_idx: int,
    heavy_vote: torch.Tensor | None,
    target_blocks: int,
    sink_n: int,
    recent_n: int,
    heavy_n: int,
    query_n: int,
    tau_n: int,
    random_fill_seed: int,
    random_fill_sample_idx: int,
) -> StaticSelection:
    """S/R/H are common; Q is head-specific only when its budget is nonzero."""
    static_target = int(target_blocks) - int(tau_n)
    selected = torch.zeros(n_blocks, dtype=torch.bool, device=device)

    sink_blocks = tuple(range(0, min(sink_n, n_blocks)))
    selected[:min(sink_n, n_blocks)] = True
    sink_added = int(selected.sum().item())

    before = int(selected.sum().item())
    recent_blocks = ()
    if recent_n > 0:
        recent_start = max(0, n_blocks - recent_n)
        recent_blocks = tuple(range(recent_start, n_blocks))
        selected[recent_start:n_blocks] = True
    recent_added = int(selected.sum().item()) - before

    if heavy_n > 0:
        if heavy_vote is None:
            raise RuntimeError('heavy_n > 0 but heavy_vote is unavailable')
        heavy_blocks = _pick_positive_component(
            heavy_vote,
            heavy_n,
            selected,
        )
    else:
        heavy_blocks = ()

    if query_n > 0:
        info = skv_cache.layers.get(int(layer_idx))
        scores = None if info is None else info.get('query_scores')
        if scores is None:
            raise RuntimeError(f'Layer {layer_idx} has no W32/K7 query_scores')
        if kv_head_idx >= int(scores.shape[0]):
            raise RuntimeError(
                f'Layer {layer_idx} query_scores has {scores.shape[0]} KV heads, '
                f'requested {kv_head_idx}'
            )
        head_score = scores[kv_head_idx, :n_blocks].to(
            device=selected.device,
            dtype=torch.float32,
        )
        query_blocks = _pick_positive_component(
            head_score,
            query_n,
            selected,
        )
    else:
        query_blocks = ()

    sample_key = (
        int(random_fill_sample_idx)
        + int(layer_idx) * 1009
        + int(kv_head_idx) * 9176
    )
    before_random = selected.clone()
    random_added = _fixed_seed_random_fill_blocks(
        selected,
        static_target,
        base_seed=random_fill_seed,
        sample_idx=sample_key,
    )
    random_blocks = tuple(
        int(x) for x in (selected & ~before_random).nonzero(as_tuple=True)[0].detach().cpu().tolist()
    )
    blocks = tuple(
        int(x)
        for x in selected.nonzero(as_tuple=True)[0].detach().cpu().tolist()
    )
    return StaticSelection(
        blocks=blocks,
        target_blocks=int(target_blocks),
        tau_block_budget=int(tau_n),
        sink_added=sink_added,
        recent_added=recent_added,
        heavy_added=len(heavy_blocks),
        query_added=len(query_blocks),
        random_added=int(random_added),
        sink_blocks=sink_blocks,
        recent_blocks=recent_blocks,
        heavy_blocks=heavy_blocks,
        query_blocks=query_blocks,
        random_blocks=random_blocks,
    )


class FixedHeadEvictionPolicy:
    name = 'fixed_head'
    resolve_component_counts = staticmethod(_resolve_component_counts)
    collect_global_static_votes = staticmethod(_collect_global_static_votes)
    select_common_static_blocks = staticmethod(_select_common_static_blocks)
    has_head_specific_query = staticmethod(_has_head_specific_query)
    select_head_static_blocks = staticmethod(_select_head_static_blocks)
    rank_one_gqa_group_lags = staticmethod(_rank_one_gqa_group_lags)


def _correct_head_budgets(capacities_float: torch.Tensor, rounded: torch.Tensor, *, total_budget: int, maximum_per_head: int) -> torch.Tensor:
    capacities = rounded.to(dtype=torch.long).clamp_(0, int(maximum_per_head))
    residual = capacities_float - capacities.float()
    delta = int(total_budget) - int(capacities.sum().item())
    order = torch.argsort(residual, descending=(delta > 0)).tolist()
    while delta != 0:
        progressed = False
        for head in order:
            if delta > 0 and capacities[head] < maximum_per_head:
                capacities[head] += 1
                delta -= 1
                progressed = True
            elif delta < 0 and capacities[head] > 0:
                capacities[head] -= 1
                delta += 1
                progressed = True
            if delta == 0:
                break
        if not progressed:
            raise RuntimeError('Unable to correct adaptive Tau budgets exactly')
    return capacities


class AdaptiveHeadEvictionPolicy(FixedHeadEvictionPolicy):
    name = 'adaptive_head_v1'

    def __init__(self, floor_alpha: float=0.20):
        if not 0.0 <= floor_alpha <= 1.0:
            raise ValueError(f'head floor alpha must be in [0,1], got {floor_alpha}')
        self.floor_alpha = float(floor_alpha)

    def allocate_tau_budgets(
        self,
        skv_cache,
        *,
        layer_idx: int,
        num_kv_heads: int,
        query_block: int,
        full_prompt_blocks: int,
        sink_n: int,
        recent_n: int,
        static_blocks: Sequence[int],
        tau_query_gate_lambda: float,
        average_tau_budget: int,
        max_tau_budget: int,
    ):
        info = skv_cache.layers.get(int(layer_idx))
        if info is None or info.get('corr') is None:
            raise RuntimeError(f'Layer {layer_idx} has no continuous corr')

        corr = info['corr'].to(dtype=torch.float32)
        num_query_heads = int(corr.shape[0])
        if num_query_heads % num_kv_heads != 0:
            raise RuntimeError(
                f'GQA head mismatch: Hq={num_query_heads}, Hkv={num_kv_heads}'
            )
        group_size = num_query_heads // num_kv_heads
        length = min(int(corr.shape[1]), int(query_block) + 1)
        min_lag = max(1, int(recent_n))
        max_lag = min(
            length - 1,
            int(query_block) - int(sink_n),
            int(full_prompt_blocks) - 1,
        )
        if max_lag < min_lag:
            if int(average_tau_budget) > 0:
                raise RuntimeError(
                    'No eligible lag for adaptive Tau allocation: '
                    f'layer={layer_idx}, sink_n={sink_n}, recent_n={recent_n}'
                )
            return [0] * int(num_kv_heads)

        eligible_count = max_lag - min_lag + 1
        scores = corr[:, min_lag:max_lag + 1].reshape(
            num_kv_heads,
            group_size,
            eligible_count,
        ).mean(dim=1)
        scores = scores - scores.min(dim=-1, keepdim=True).values
        scores = scores / scores.max(dim=-1, keepdim=True).values.clamp_min(1e-6)

        query_scores = info.get('query_scores')
        gate_lambda = float(tau_query_gate_lambda)
        if query_scores is not None and gate_lambda > 0.0:
            mapped_blocks = int(query_block) - torch.arange(
                min_lag,
                max_lag + 1,
                dtype=torch.long,
                device=query_scores.device,
            )
            observation = query_scores[
                :num_kv_heads,
                :,
            ].to(dtype=torch.float32).index_select(1, mapped_blocks)
            observation = observation.clamp_min(0.0)

            static_set = {int(x) for x in static_blocks}
            if static_set:
                static_mask = torch.tensor(
                    [int(block_id) in static_set for block_id in mapped_blocks.tolist()],
                    dtype=torch.bool,
                    device=observation.device,
                )
                observation = observation.masked_fill(static_mask.unsqueeze(0), 0.0)

            observation = observation / observation.max(
                dim=-1,
                keepdim=True,
            ).values.clamp_min(1e-6)
            scores = scores * (1.0 + gate_lambda * observation)

        sorted_scores = torch.sort(scores, dim=-1, descending=True).values
        average = min(
            max(int(average_tau_budget), 0),
            int(max_tau_budget),
            int(sorted_scores.shape[1]),
        )
        total = int(num_kv_heads * average)
        if total == 0:
            return [0] * int(num_kv_heads)

        global_indices = torch.topk(
            sorted_scores.reshape(-1),
            k=total,
            largest=True,
            sorted=False,
        ).indices
        head_ids = torch.div(
            global_indices,
            sorted_scores.shape[1],
            rounding_mode='floor',
        )
        raw_counts = torch.zeros(
            num_kv_heads,
            dtype=torch.long,
            device=sorted_scores.device,
        )
        raw_counts.scatter_add_(0, head_ids, torch.ones_like(head_ids))
        floor_capacity = int(average * self.floor_alpha)
        capacities_float = (
            raw_counts.float() * (1.0 - self.floor_alpha)
            + float(floor_capacity)
        )
        capacities = _correct_head_budgets(
            capacities_float,
            torch.round(capacities_float),
            total_budget=total,
            maximum_per_head=int(max_tau_budget),
        )
        return [int(x) for x in capacities.detach().cpu().tolist()]


_FIXED_POLICY = FixedHeadEvictionPolicy()

@torch.no_grad()
def install_dynamic_tau_eviction(
    past_key_values,
    skv_cache,
    *,
    total_block_ratio=0.2,
    sink_block_ratio=0.02,
    recent_block_ratio=0.02,
    heavy_block_ratio=0.0,
    query_block_ratio=0.06,
    tau_block_ratio=0.10,
    tau_window=1,
    tau_query_gate_lambda=None,
    random_fill_seed=2026,
    random_fill_sample_idx=0,
    max_decode_tokens,
    head_budget_mode='fixed',
    head_floor_alpha=0.20,
    decode_backend='auto',
    debug=False,
):
    """Install the default SpectraKV policy (S2/R2/Q6/Tau10).

    Query Top-K blocks are selected once after prefill and remain at fixed
    absolute prompt positions.  Dynamic Tau blocks follow the frozen lag
    schedule and change only at query-block boundaries.

    ``tau_query_gate_lambda`` defaults to the environment variable
    ``SKV_TAU_QUERY_GATE_LAMBDA`` and then to 0.5. Set it to 0 to recover the
    spectral-only Tau ranking without changing the experiment driver.
    """
    if tau_query_gate_lambda is None:
        tau_query_gate_lambda = float(
            os.environ.get('SKV_TAU_QUERY_GATE_LAMBDA', '0.5')
        )
    tau_query_gate_lambda = float(tau_query_gate_lambda)
    if tau_query_gate_lambda < 0.0:
        raise ValueError(
            'tau_query_gate_lambda must be non-negative, '
            f'got {tau_query_gate_lambda}'
        )

    common = dict(
        total_block_ratio=total_block_ratio,
        sink_block_ratio=sink_block_ratio,
        recent_block_ratio=recent_block_ratio,
        heavy_block_ratio=heavy_block_ratio,
        query_block_ratio=query_block_ratio,
        tau_block_ratio=tau_block_ratio,
        tau_window=tau_window,
        tau_query_gate_lambda=tau_query_gate_lambda,
        random_fill_seed=random_fill_seed,
        random_fill_sample_idx=random_fill_sample_idx,
        max_decode_tokens=max_decode_tokens,
        debug=debug,
    )
    if head_budget_mode == 'fixed':
        ratio = install_dynamic_tau_runtime(
            past_key_values,
            skv_cache,
            policy=_FIXED_POLICY,
            **common,
        )
        return past_key_values, ratio
    if head_budget_mode == 'adaptive':
        policy = AdaptiveHeadEvictionPolicy(head_floor_alpha)
        return install_adaptive_head_runtime(
            past_key_values,
            skv_cache,
            policy=policy,
            decode_backend=decode_backend,
            **common,
        )
    raise ValueError(f'Unknown head_budget_mode: {head_budget_mode}')

__all__ = ['ChunkPrefillState', 'get_chunk_state', 'spectrakv_evict_attention_forward', 'finalize_chunk_prefill', 'trim_kv_cache_by_fingerprint', 'TauTransition', 'StaticSelection', 'GQAHeadTauState', 'LayerGQATauState', 'GQADynamicTauState', 'AdaptiveHeadEvictionPolicy', 'install_dynamic_tau_eviction', 'spectrakv_dynamic_tau_attention_forward', 'get_dynamic_tau_stats']
