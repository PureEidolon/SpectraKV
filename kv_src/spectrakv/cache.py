# BUILD_ID: SKV_CACHE_QUERY_OBS_NODIST_FAST_V6_20260727
"""SpectraKV fingerprint cache and block-level scoring."""

"""
SpectraKV 指纹缓存模块

Prefill 阶段写入每层的 τ 集合和 heavy-hitter 列位置，
Decode 阶段读取并构造 sparse attention mask。
"""
import math
import torch
import torch.nn.functional as F
from typing import Dict, Optional

class SpectraKVCache:
    """
    全局指纹缓存，每层存储：
      - tau_mask: [H, N_blocks] bool, 重要 τ 偏移
      - heavy_cols: [H, N_blocks] bool, heavy-hitter K blocks
      - keep_sink: int, sink block 数量
      - keep_recent: int, recent block 数量
      - n_blocks: int, prefill 时的 block 数量
    """

    def __init__(self, block_size: int=128):
        self.block_size = block_size
        self.layers: Dict[int, dict] = {}
        self.enabled = False

    def clear(self):
        self.layers.clear()

    def store(
        self,
        layer_idx: int,
        tau_mask: Optional[torch.Tensor],
        heavy_cols: Optional[torch.Tensor],
        keep_sink: int,
        keep_recent: int,
        n_blocks: int,
        query_mask: Optional[torch.Tensor] = None,
        corr: Optional[torch.Tensor] = None,
        query_scores: Optional[torch.Tensor] = None,
    ):
        # ``tau_mask`` and ``query_mask`` are retained in the signature only
        # for old call-site compatibility.  The current runtime ranks the
        # continuous correlation and W32/K7 query scores directly, so keeping
        # the binary masks would only add prefill work and retained memory.
        del tau_mask
        del query_mask
        self.layers[layer_idx] = {
            'tau_mask': None,
            'query_mask': None,
            'corr': None if corr is None else corr.detach().float().cpu(),
            'heavy_cols': heavy_cols,
            'query_scores': (
                None
                if query_scores is None
                else query_scores.detach().float().cpu()
            ),
            'keep_sink': keep_sink,
            'keep_recent': keep_recent,
            'n_blocks': n_blocks,
        }

    def has(self, layer_idx: int) -> bool:
        return layer_idx in self.layers

    def build_decode_mask(self, layer_idx: int, current_pos: int, kv_len: int, H: int, device: torch.device, use_tau: bool=True, use_sink: bool=True, use_recent: bool=True, use_heavy_cols: bool=True, tau_window: int=0) -> torch.Tensor:
        """
        为 decode 阶段构造 [1, H, 1, kv_len] 的 attention mask。
        True = attend, False = skip.

        Args:
            current_pos: 当前 query 的 token 位置
            kv_len: KV cache 总长度
            H: head 数量
            tau_window: τ 命中位置向两侧扩展的 block 数，0=只保留τ本身
        """
        if layer_idx not in self.layers:
            return torch.ones(1, H, 1, kv_len, dtype=torch.bool, device=device)
        info = self.layers[layer_idx]
        tau_mask = info['tau_mask']
        heavy_cols = info['heavy_cols']
        keep_sink = info['keep_sink']
        keep_recent = info['keep_recent']
        bs = self.block_size
        N_blocks = (kv_len + bs - 1) // bs
        current_block = current_pos // bs
        block_mask = torch.zeros(H, N_blocks, dtype=torch.bool, device=device)
        if use_tau and tau_mask is not None:
            tau_on_device = tau_mask[:, :current_block + 1]
            n_tau = tau_on_device.shape[1]
            tau_indices = torch.arange(n_tau, device=device)
            target_blocks = current_block - tau_indices
            if tau_window > 0:
                offsets = torch.arange(-tau_window, tau_window + 1, device=device)
                target_expanded_all = target_blocks.unsqueeze(1) + offsets.unsqueeze(0)
                target_flat = target_expanded_all.reshape(-1)
                valid_flat = (target_flat >= 0) & (target_flat < N_blocks)
                hit_base = tau_on_device
                hit_expanded = hit_base.unsqueeze(2).expand(-1, -1, 2 * tau_window + 1)
                hit_flat = hit_expanded.reshape(H, -1)
                hit_flat = hit_flat & valid_flat.unsqueeze(0)
                target_safe = target_flat.clamp(0, N_blocks - 1)
                target_safe_expanded = target_safe.unsqueeze(0).expand(H, -1)
                block_mask.scatter_(1, target_safe_expanded, hit_flat)
            else:
                valid = (target_blocks >= 0) & (target_blocks < N_blocks)
                hit = tau_on_device & valid.unsqueeze(0)
                target_safe = target_blocks.clamp(0, N_blocks - 1)
                target_expanded = target_safe.unsqueeze(0).expand(H, -1)
                block_mask.scatter_(1, target_expanded, hit)
        if use_sink and keep_sink > 0:
            block_mask[:, :min(keep_sink, N_blocks)] = True
        if use_recent and keep_recent > 0:
            recent_start = max(0, current_block - keep_recent + 1)
            block_mask[:, recent_start:current_block + 1] = True
        if use_heavy_cols and heavy_cols is not None:
            hc_len = min(N_blocks, heavy_cols.shape[1])
            block_mask[:, :hc_len] = block_mask[:, :hc_len] | heavy_cols[:, :hc_len]
        idx_k = torch.arange(N_blocks, device=device)
        block_mask = block_mask & (idx_k <= current_block).unsqueeze(0)
        token_mask = block_mask.repeat_interleave(bs, dim=1)[:, :kv_len]
        return token_mask.unsqueeze(0).unsqueeze(2)

def block_mean_pool(x: torch.Tensor, block_size: int) -> torch.Tensor:
    L, H, D = x.shape
    N = (L + block_size - 1) // block_size
    pad_len = N * block_size - L
    if pad_len > 0:
        x = F.pad(x, (0, 0, 0, 0, 0, pad_len))
    x = x.view(N, block_size, H, D)
    return x.mean(dim=1)

def batch_fft_cross_correlation(
    Q_b,
    K_b,
    local_window=0,
    keep_sink=0,
):
    """
    Compute the complete continuous causal lag correlation.

    No explicit distance-dependent weighting is applied.

    Each lag is normalized only by its number of valid QK pairs:

        S(tau) = sum_i Q[i]^T K[i-tau] / (N - tau)

    ``local_window`` and ``keep_sink`` are retained only for
    call-site compatibility. The legal Tau interval is selected later
    according to the actual Recent and Sink budgets.
    """
    del local_window
    del keep_sink

    N, H, D = Q_b.shape
    device = Q_b.device

    Q_t = (
        Q_b.permute(1, 2, 0)
        .contiguous()
        .float()
    )
    K_t = (
        K_b.permute(1, 2, 0)
        .contiguous()
        .float()
    )

    fft_size = 2 * N

    Q_fft = torch.fft.rfft(
        Q_t,
        n=fft_size,
        dim=-1,
    )
    K_fft = torch.fft.rfft(
        K_t,
        n=fft_size,
        dim=-1,
    )

    cross_spectrum = Q_fft * torch.conj(K_fft)

    corr_per_dim = torch.fft.irfft(
        cross_spectrum,
        n=fft_size,
        dim=-1,
    )

    corr_total = corr_per_dim.sum(dim=1)

    # [Hq, N], where tau = 0, 1, ..., N-1.
    corr_causal_sum = corr_total[:, :N]

    tau = torch.arange(
        N,
        device=device,
        dtype=torch.float32,
    )

    # 只做对角线长度平均，不再附加任何距离权重。
    num_pairs = (N - tau).clamp(min=1.0)

    corr_causal = (
        corr_causal_sum
        / num_pairs.unsqueeze(0)
    )

    # tau=0 是自相关，不作为远程 Tau 候选。
    corr_causal[:, 0] = 0.0

    return corr_causal

def extract_tau_set(
    corr,
    local_window,
    keep_sink,
    keep_recent,
    corr_threshold=0.85,
):
    """Build the legacy binary Tau mask inside the Sink/Recent legal range.

    Fixed-PHYS V3 ranks the stored continuous ``corr`` directly, so the final
    Tau interval is enforced again in ``skv_eviction.py`` using the actual
    absolute component counts. ``local_window`` is intentionally ignored.
    """
    del local_window

    H, N = corr.shape
    remote_start = max(1, int(keep_recent))
    remote_end = min(N, N - int(keep_sink))

    tau_mask = torch.zeros(H, N, dtype=torch.bool, device=corr.device)
    if remote_start >= remote_end:
        return tau_mask

    corr_remote = corr[:, remote_start:remote_end]
    corr_remote = corr_remote - corr_remote.min(dim=-1, keepdim=True).values
    corr_max = corr_remote.max(dim=-1, keepdim=True).values.clamp(min=1e-6)
    remote_mask = (corr_remote / corr_max) >= corr_threshold
    tau_mask[:, remote_start:remote_end] = remote_mask
    return tau_mask

def detect_heavy_columns(Q_b: torch.Tensor, K_b: torch.Tensor, column_topk_ratio: float=0.1, col_start_offset: int=4, col_end_offset: int=5, novelty_penalty_weight: float=0.0) -> torch.Tensor:
    N, H, D = Q_b.shape
    device = Q_b.device
    Q_t = Q_b.permute(1, 0, 2).contiguous().float()
    K_t = K_b.permute(1, 0, 2).contiguous().float()
    Q_cumsum = Q_t.cumsum(dim=1)
    Q_total = Q_cumsum[:, -1, :]
    partial_sum = Q_total.unsqueeze(1) - Q_cumsum
    col_dot = (partial_sum * K_t).sum(dim=-1) / D ** 0.5
    idx_j = torch.arange(N, device=device).float()
    col_valid_count = (N - idx_j - 1).clamp(min=1)
    col_mean = col_dot / col_valid_count.unsqueeze(0)
    if novelty_penalty_weight > 0:
        K_global_mean = K_t.mean(dim=1, keepdim=True)
        K_norm = K_t / (K_t.norm(dim=-1, keepdim=True) + 1e-06)
        global_norm = K_global_mean / (K_global_mean.norm(dim=-1, keepdim=True) + 1e-06)
        similarity_to_global = (K_norm * global_norm).sum(dim=-1)
        novelty_score = 1.0 - similarity_to_global
        penalty_scale = col_mean.abs().mean(dim=-1, keepdim=True) + 1e-06
        col_mean = col_mean - novelty_penalty_weight * novelty_score * penalty_scale
    col_start = col_start_offset
    col_end = N - col_end_offset
    if col_end <= col_start:
        return torch.zeros(H, N, dtype=torch.bool, device=device)
    col_mean_valid = col_mean[:, col_start:col_end]
    num_valid_cols = col_mean_valid.shape[1]
    topk_count = max(1, int(num_valid_cols * column_topk_ratio))
    topk_count = min(topk_count, num_valid_cols)
    _, topk_indices = torch.topk(col_mean_valid, k=topk_count, dim=-1)
    topk_global_indices = topk_indices + col_start
    col_selected = torch.zeros(H, N, dtype=torch.bool, device=device)
    col_selected.scatter_(1, topk_global_indices, True)
    return col_selected

@torch.no_grad()
def compute_observation_query_block_scores(query_states: torch.Tensor, key_states: torch.Tensor, *, block_size: int=128, window_size: int=32, kernel_size: int=7, pooling: str='maxpool', gqa_func: str='mean', query_chunk_size: int=8, scale: Optional[float]=None) -> torch.Tensor:
    """AdaKV-style W-query attention scores, returned as continuous physical-KV-head block scores [Hkv, N]."""
    if query_states.ndim != 4 or key_states.ndim != 4 or query_states.shape[0] != 1 or key_states.shape[0] != 1:
        raise ValueError(f'Expected Q=[1,Hq,W,D], K=[1,Hkv,L,D], got {tuple(query_states.shape)} and {tuple(key_states.shape)}')
    _, hq, available_q, d = query_states.shape
    _, hkv, prompt_len, kd = key_states.shape
    if d != kd or hq % hkv != 0:
        raise ValueError(f'Invalid GQA geometry: Hq={hq}, Hkv={hkv}, Dq={d}, Dk={kd}')
    if kernel_size <= 0 or kernel_size % 2 == 0 or pooling not in {'maxpool', 'avgpool'} or gqa_func not in {'mean', 'max'}:
        raise ValueError('kernel_size must be positive odd; pooling=maxpool|avgpool; gqa_func=mean|max')
    window = min(int(window_size), int(available_q), int(prompt_len))
    n_blocks = (prompt_len + block_size - 1) // block_size
    if window <= 0 or prompt_len <= window:
        return torch.zeros(hkv, n_blocks, dtype=torch.float32, device=key_states.device)
    q = query_states[:, :, -window:, :]
    groups = hq // hkv
    q = q.reshape(1, hkv, groups, window, d)
    history_len = prompt_len - window
    token_scores = torch.empty(hkv, history_len, dtype=torch.float32, device=key_states.device)
    tail_positions = torch.arange(window, device=key_states.device)
    scale = float(scale if scale is not None else 1.0 / math.sqrt(d))
    chunk = max(1, int(query_chunk_size))
    for head in range(hkv):
        group_mass = torch.zeros(groups, history_len, dtype=torch.float32, device=key_states.device)
        k_head = key_states[0, head]
        for start in range(0, window, chunk):
            end = min(start + chunk, window)
            logits = torch.einsum('gcd,ld->gcl', q[0, head, :, start:end], k_head)
            logits.mul_(scale)
            query_positions = torch.arange(start, end, device=key_states.device)
            future_tail = tail_positions.unsqueeze(0) > query_positions.unsqueeze(1)
            logits[..., history_len:].masked_fill_(future_tail.unsqueeze(0), torch.finfo(logits.dtype).min)
            probs = F.softmax(logits, dim=-1, dtype=torch.float32)
            group_mass.add_(probs[:, :, :history_len].sum(dim=1))
            del logits, probs
        group_mean = group_mass / float(window)
        token_scores[head] = group_mean.mean(dim=0) if gqa_func == 'mean' else group_mean.max(dim=0).values
    pooled = F.max_pool1d(token_scores.unsqueeze(0), kernel_size, stride=1, padding=kernel_size // 2)[0] if pooling == 'maxpool' else F.avg_pool1d(token_scores.unsqueeze(0), kernel_size, stride=1, padding=kernel_size // 2)[0]
    padded = F.pad(pooled, (0, n_blocks * block_size - history_len), value=0.0)
    return padded.view(hkv, n_blocks, block_size).amax(dim=-1)

def detect_query_aware_blocks(Q_b: torch.Tensor, K_b: torch.Tensor, topk_ratio: float=0.1, col_start_offset: int=0, col_end_offset: int=0) -> torch.Tensor:
    """
    用最后一个 block 的 query（最接近 decode 起点）对所有历史 block 打分，
    捕捉"和即将要回答的问题最相关"的信号，区别于 heavy_cols 的
    "被大量 query 关注"这种统计意义上的重要性。
    """
    N, H, D = Q_b.shape
    device = Q_b.device
    q_last = Q_b[-1].float()
    K_t = K_b.permute(1, 0, 2).contiguous().float()
    scores = torch.einsum('hd,hnd->hn', q_last, K_t) / D ** 0.5
    col_start = col_start_offset
    col_end = N - col_end_offset
    if col_end <= col_start:
        return torch.zeros(H, N, dtype=torch.bool, device=device)
    scores_valid = scores[:, col_start:col_end]
    num_valid = scores_valid.shape[1]
    k = max(1, int(num_valid * topk_ratio))
    k = min(k, num_valid)
    _, topk_idx = torch.topk(scores_valid, k=k, dim=-1)
    topk_global = topk_idx + col_start
    selected = torch.zeros(H, N, dtype=torch.bool, device=device)
    selected.scatter_(1, topk_global, True)
    return selected

@torch.no_grad()
def extract_fingerprints_for_layer(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    block_size: int = 128,
    sink_ratio: float = 0.01,
    recent_ratio: float = 0.01,
    local_span_ratio: float = 0.02,
    corr_threshold: float = 0.85,
    column_topk_ratio: float = 0.1,
    enable_heavy_cols: bool = True,
    enable_query_mask: bool = False,
) -> dict:
    """Extract only the continuous signals used by the current runtime.

    The legacy binary Tau and Query masks are intentionally not materialized.
    ``local_span_ratio``, ``corr_threshold`` and ``enable_query_mask`` remain
    accepted so existing callers do not need to change.
    """
    del corr_threshold
    del enable_query_mask

    L = query_states.shape[2]
    q_unpad = query_states.squeeze(0).transpose(0, 1).contiguous()
    k_unpad = key_states.squeeze(0).transpose(0, 1).contiguous()
    Q_b = block_mean_pool(q_unpad, block_size)
    K_b = block_mean_pool(k_unpad, block_size)
    N = Q_b.shape[0]

    keep_sink = 0 if sink_ratio <= 0.0 else max(1, int(N * sink_ratio))
    keep_recent = 0 if recent_ratio <= 0.0 else max(1, int(N * recent_ratio))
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

    corr_cpu = corr.detach().float().cpu()
    del q_unpad, k_unpad, Q_b, K_b, corr
    return {
        'tau_mask': None,
        'corr': corr_cpu,
        'heavy_cols': heavy_cols,
        'query_mask': None,
        'keep_sink': keep_sink,
        'keep_recent': keep_recent,
        'n_blocks': N,
    }

_global_cache = SpectraKVCache()

def query_aware_topk_supplement(query_states: 'torch.Tensor', key_states: 'torch.Tensor', sparse_mask: 'torch.Tensor', block_size: int=128, topk_blocks: int=3) -> 'torch.Tensor':
    """
    对 sparse_mask 未覆盖的 K blocks 做 query-aware 打分，
    补选 top-k 个高分 block 加入 mask。

    只扫描未选中的 block，开销 = O(未选中 block 数)，很小。

    Args:
        query_states: [1, H, 1, D] 当前 query
        key_states: [1, H, kv_len, D] 完整 KV
        sparse_mask: [1, H, 1, kv_len] 已有的 bool mask
        block_size: block 大小
        topk_blocks: 补选几个 block

    Returns:
        updated_mask: [1, H, 1, kv_len] 补选后的 mask
    """
    import torch
    _, H, _, kv_len = sparse_mask.shape
    D = query_states.shape[-1]
    device = query_states.device
    N_blocks = (kv_len + block_size - 1) // block_size
    token_mask = sparse_mask.squeeze(0).squeeze(1)
    pad_len = N_blocks * block_size - kv_len
    if pad_len > 0:
        token_mask_padded = torch.nn.functional.pad(token_mask, (0, pad_len), value=True)
    else:
        token_mask_padded = token_mask
    block_selected = token_mask_padded.view(H, N_blocks, block_size).any(dim=2)
    k = key_states.squeeze(0)
    if pad_len > 0:
        k_padded = torch.nn.functional.pad(k, (0, 0, 0, pad_len))
    else:
        k_padded = k
    K_blocks = k_padded.view(H, N_blocks, block_size, D).mean(dim=2)
    q = query_states.squeeze(0).squeeze(1)
    scores = torch.bmm(K_blocks.float(), q.float().unsqueeze(2)).squeeze(2) / D ** 0.5
    scores.masked_fill_(block_selected, float('-inf'))
    k_actual = min(topk_blocks, N_blocks)
    _, topk_idx = torch.topk(scores, k=k_actual, dim=-1)
    updated_mask = sparse_mask.clone()
    block_supplement = torch.zeros(H, N_blocks, dtype=torch.bool, device=device)
    block_supplement.scatter_(1, topk_idx, True)
    token_supplement = block_supplement.repeat_interleave(block_size, dim=1)[:, :kv_len]
    updated_mask[0, :, 0, :] = updated_mask[0, :, 0, :] | token_supplement
    return updated_mask

def get_cache() -> SpectraKVCache:
    return _global_cache
