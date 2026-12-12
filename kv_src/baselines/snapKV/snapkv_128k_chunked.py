"""
Memory-bounded SnapKV for long-context Llama/GQA inference.

Design
------
1. Chunked prefill uses the model's original optimized attention implementation
   and keeps the full prompt cache in native GQA form (e.g. 8 KV heads).
2. On the final prefill chunk, capture the RoPE-applied observation-window
   queries for every query head.
3. After prefill, reproduce SnapKV's per-query-head scoring against the full
   native KV cache, processing one KV-head group at a time. This avoids
   materializing repeat_kv(full_128k) on GPU.
4. Replace the prompt cache with the selected per-query-head cache.
5. Decode one token at a time with SDPA over the compressed 32-head cache.

The selection rule follows the original SnapKV source: observation-window QK
scores, causal masking inside the observation window, fp32 softmax, sum over
observation queries, 1D pooling, per-head top-k, and retaining the recent window.
"""

from __future__ import annotations

import inspect
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _index_legacy_rope(
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor],
    q_len: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalize legacy RoPE outputs to [batch, seq, dim] or [seq, dim]."""
    if position_ids is None:
        if cos.shape[-2] != q_len:
            cos = cos[..., -q_len:, :]
            sin = sin[..., -q_len:, :]
        return cos, sin

    max_pos = int(position_ids.max().item()) if position_ids.numel() else -1
    if cos.shape[-2] > q_len and cos.shape[-2] > max_pos:
        if cos.ndim == 2:
            cos = cos[position_ids]
            sin = sin[position_ids]
        elif cos.ndim == 3 and cos.shape[0] == 1:
            cos = cos[0][position_ids]
            sin = sin[0][position_ids]
    return cos, sin


def _broadcast_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to x shaped [B, H, Q, D]."""
    if cos.ndim == 2:  # [Q, D]
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    elif cos.ndim == 3:  # [B, Q, D]
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    elif cos.ndim != 4:
        raise RuntimeError(f"Unsupported RoPE shape: cos={tuple(cos.shape)}")

    cos = cos.to(device=x.device, dtype=x.dtype)
    sin = sin.to(device=x.device, dtype=x.dtype)
    return (x * cos) + (_rotate_half(x) * sin)


def _extract_bound_arguments(module: Any, args: tuple, kwargs: dict) -> Dict[str, Any]:
    original = module._snapkv128k_original_forward
    try:
        signature = inspect.signature(original)
        bound = signature.bind_partial(*args, **kwargs)
        return dict(bound.arguments)
    except (TypeError, ValueError):
        result = dict(kwargs)
        if args and "hidden_states" not in result:
            result["hidden_states"] = args[0]
        return result



def _module_dims(module: Any) -> Tuple[int, int, int, int]:
    config = module.config
    num_heads = int(getattr(module, "num_heads", config.num_attention_heads))
    num_kv_heads = int(getattr(module, "num_key_value_heads", config.num_key_value_heads))
    head_dim = int(
        getattr(
            module,
            "head_dim",
            getattr(config, "head_dim", config.hidden_size // config.num_attention_heads),
        )
    )
    hidden_size = int(getattr(module, "hidden_size", config.hidden_size))
    return num_heads, num_kv_heads, head_dim, hidden_size


def _project_rotated_qk(
    module: Any,
    hidden_states: torch.Tensor,
    position_ids: Optional[torch.Tensor],
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project Q/K and apply the model's RoPE without changing model state."""
    bsz, q_len, _ = hidden_states.shape
    num_heads, num_kv_heads, head_dim, _ = _module_dims(module)

    query_states = module.q_proj(hidden_states).view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
    key_states = module.k_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)

    cos: torch.Tensor
    sin: torch.Tensor
    if position_embeddings is not None:
        cos, sin = position_embeddings
    elif hasattr(module, "rotary_emb"):
        try:
            cos, sin = module.rotary_emb(key_states, position_ids)
        except TypeError:
            if position_ids is None:
                seq_len = q_len
            else:
                seq_len = int(position_ids.max().item()) + 1
            cos, sin = module.rotary_emb(key_states, seq_len=seq_len)
        cos, sin = _index_legacy_rope(cos, sin, position_ids, q_len)
    else:
        raise RuntimeError(
            "Cannot obtain RoPE embeddings. Use a Transformers version that passes "
            "position_embeddings to LlamaAttention, or exposes self.rotary_emb."
        )

    query_states = _broadcast_rope(query_states, cos, sin)
    key_states = _broadcast_rope(key_states, cos, sin)
    return query_states, key_states


def _repeat_new_kv(x: torch.Tensor, groups: int) -> torch.Tensor:
    if groups == 1:
        return x
    bsz, kv_heads, q_len, dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, kv_heads, groups, q_len, dim)
        .reshape(bsz, kv_heads * groups, q_len, dim)
    )


@dataclass
class SnapKV128KState:
    window_size: int = 32
    capacity: int = 2048
    budget_ratio: float = 0.20
    kernel_size: int = 5
    pooling: str = "avgpool"
    is_last_chunk: bool = False
    compressed: bool = False
    total_seq_len_hint: int = 0
    observation_queries: Dict[int, torch.Tensor] = field(default_factory=dict)

    def clear(self) -> None:
        self.is_last_chunk = False
        self.compressed = False
        self.total_seq_len_hint = 0
        self.observation_queries.clear()

    def resolved_capacity(self, seq_len: int) -> int:
        if self.capacity > 0:
            capacity = self.capacity
        else:
            capacity = int(seq_len * self.budget_ratio)
        capacity = max(self.window_size + 1, capacity)
        return min(seq_len, capacity)


_STATE = SnapKV128KState()


def get_snapkv128k_state() -> SnapKV128KState:
    return _STATE


def _detect_return_cache(original_forward: Any) -> bool:
    try:
        source = inspect.getsource(original_forward)
        returns = re.findall(r"return\s+([^\n]+)", source)
        return bool(returns and "past_key_value" in returns[-1])
    except (OSError, TypeError):
        return True


def install_snapkv128k(model: torch.nn.Module) -> None:
    """Patch every Llama self-attention module while preserving its prefill forward."""
    for name, module in model.named_modules():
        if name.split(".")[-1] != "self_attn":
            continue
        if not hasattr(module, "_snapkv128k_original_forward"):
            module._snapkv128k_original_forward = module.forward
            module._snapkv128k_returns_cache = _detect_return_cache(module.forward)
        module.forward = snapkv128k_forward.__get__(module, module.__class__)


def snapkv128k_forward(self: Any, *args: Any, **kwargs: Any):
    state = get_snapkv128k_state()
    bound = _extract_bound_arguments(self, args, kwargs)
    hidden_states = bound.get("hidden_states")

    if not state.compressed:
        if state.is_last_chunk:
            if hidden_states is None:
                raise RuntimeError("SnapKV128K could not locate hidden_states in attention forward.")
            position_ids = bound.get("position_ids")
            position_embeddings = bound.get("position_embeddings")
            query_states, _ = _project_rotated_qk(
                self, hidden_states, position_ids, position_embeddings
            )
            window = min(state.window_size, query_states.shape[-2])
            state.observation_queries[int(self.layer_idx)] = (
                query_states[..., -window:, :].detach()
            )
            del query_states
        return self._snapkv128k_original_forward(*args, **kwargs)

    return _snapkv128k_decode_forward(self, bound)


def _snapkv128k_decode_forward(self: Any, bound: Dict[str, Any]):
    hidden_states = bound.get("hidden_states")
    if hidden_states is None:
        raise RuntimeError("SnapKV128K decode could not locate hidden_states.")

    past_key_value = bound.get("past_key_value", bound.get("past_key_values"))
    if past_key_value is None:
        raise RuntimeError("SnapKV128K decode requires a mutable Cache object.")

    output_attentions = bool(bound.get("output_attentions", False))
    if output_attentions:
        raise NotImplementedError("SnapKV128K decode does not materialize attention weights.")

    position_ids = bound.get("position_ids")
    position_embeddings = bound.get("position_embeddings")
    query_states, key_states = _project_rotated_qk(
        self, hidden_states, position_ids, position_embeddings
    )

    bsz, q_len, _ = hidden_states.shape
    num_heads, num_kv_heads, head_dim, hidden_size = _module_dims(self)
    num_kv_groups = int(num_heads // num_kv_heads)
    value_states = self.v_proj(hidden_states).view(
        bsz, q_len, num_kv_heads, head_dim
    ).transpose(1, 2)

    key_states = _repeat_new_kv(key_states, num_kv_groups)
    value_states = _repeat_new_kv(value_states, num_kv_groups)

    layer_idx = int(self.layer_idx)
    old_k = past_key_value.key_cache[layer_idx]
    old_v = past_key_value.value_cache[layer_idx]
    full_k = torch.cat((old_k, key_states), dim=-2)
    full_v = torch.cat((old_v, value_states), dim=-2)
    past_key_value.key_cache[layer_idx] = full_k
    past_key_value.value_cache[layer_idx] = full_v

    if layer_idx == 0 and hasattr(past_key_value, "_seen_tokens"):
        past_key_value._seen_tokens += q_len

    attn_mask = None
    if q_len > 1:
        key_len = full_k.shape[-2]
        past_len = key_len - q_len
        q_pos = torch.arange(q_len, device=full_k.device)[:, None]
        k_pos = torch.arange(key_len, device=full_k.device)[None, :]
        allowed = k_pos <= (past_len + q_pos)
        attn_mask = allowed[None, None, :, :]

    attn_output = F.scaled_dot_product_attention(
        query_states,
        full_k,
        full_v,
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=False,
    )
    attn_output = attn_output.transpose(1, 2).contiguous().reshape(
        bsz, q_len, hidden_size
    )
    attn_output = self.o_proj(attn_output)

    if getattr(self, "_snapkv128k_returns_cache", True):
        return attn_output, None, past_key_value
    return attn_output, None


def _pool_scores(scores: torch.Tensor, kernel_size: int, pooling: str) -> torch.Tensor:
    if pooling == "avgpool":
        return F.avg_pool1d(
            scores, kernel_size=kernel_size, padding=kernel_size // 2, stride=1
        )
    if pooling == "maxpool":
        return F.max_pool1d(
            scores, kernel_size=kernel_size, padding=kernel_size // 2, stride=1
        )
    raise ValueError(f"Unsupported pooling mode: {pooling}")


@torch.no_grad()
def compress_snapkv128k_cache(
    model: torch.nn.Module,
    past_key_values: Any,
    seq_len: int,
) -> float:
    """Compress full native-GQA prompt cache into per-query-head SnapKV cache."""
    state = get_snapkv128k_state()
    capacity = state.resolved_capacity(seq_len)
    window = min(state.window_size, seq_len)

    layers = model.model.layers
    if len(past_key_values.key_cache) != len(layers):
        raise RuntimeError(
            f"Cache has {len(past_key_values.key_cache)} layers, model has {len(layers)}."
        )

    print(
        f"  SnapKV128K compress: seq={seq_len}, capacity={capacity}, "
        f"window={window}, native-GQA prefill -> per-query-head cache"
    )

    # 真实 KV 保留率按 K/V 张量元素数计算：
    # compressed KV elements / original native-GQA Full KV elements。
    # 这样会自动计入 Llama GQA 的 8 KV heads -> SnapKV 的 32 per-query heads 展开。
    original_kv_elements = 0
    compressed_kv_elements = 0

    for layer_idx, layer in enumerate(layers):
        if layer_idx not in state.observation_queries:
            raise RuntimeError(
                f"Missing observation queries for layer {layer_idx}. "
                "Ensure state.is_last_chunk=True on the final prefill chunk."
            )

        key_full = past_key_values.key_cache[layer_idx]
        value_full = past_key_values.value_cache[layer_idx]
        query_obs = state.observation_queries.pop(layer_idx)

        original_kv_elements += key_full.numel() + value_full.numel()

        bsz, num_kv_heads, cached_len, head_dim = key_full.shape
        num_heads = query_obs.shape[1]
        if cached_len != seq_len:
            raise RuntimeError(
                f"Layer {layer_idx}: cache length {cached_len} != seq_len {seq_len}."
            )
        if num_heads % num_kv_heads != 0:
            raise RuntimeError(
                f"num_heads={num_heads} is not divisible by num_kv_heads={num_kv_heads}."
            )

        groups = num_heads // num_kv_heads
        w = min(window, query_obs.shape[-2], cached_len)
        past_len = cached_len - w
        select_n = min(max(0, capacity - w), past_len)
        scale = 1.0 / math.sqrt(head_dim)

        out_k_heads = []
        out_v_heads = []

        for kv_head in range(num_kv_heads):
            q_group = query_obs[:, kv_head * groups : (kv_head + 1) * groups, -w:, :]
            k_head = key_full[:, kv_head : kv_head + 1, :, :]

            if select_n > 0:
                raw_scores = torch.matmul(q_group, k_head.transpose(-1, -2)) * scale
                scores = raw_scores.float()
                del raw_scores

                if w > 1:
                    future = torch.triu(
                        torch.ones((w, w), dtype=torch.bool, device=scores.device),
                        diagonal=1,
                    )
                    scores[..., -w:].masked_fill_(future[None, None, :, :], float("-inf"))

                probs = torch.softmax(scores, dim=-1)
                del scores
                importance = probs[..., :past_len].sum(dim=-2)
                del probs
                importance = _pool_scores(
                    importance, state.kernel_size, state.pooling
                )
                top_indices = importance.topk(select_n, dim=-1).indices
                del importance
            else:
                top_indices = None

            base_k = key_full[:, kv_head, :, :]
            base_v = value_full[:, kv_head, :, :]
            recent_k = base_k[:, -w:, :]
            recent_v = base_v[:, -w:, :]

            for group_idx in range(groups):
                if top_indices is not None:
                    idx = top_indices[:, group_idx, :]
                    gather_idx = idx.unsqueeze(-1).expand(-1, -1, head_dim)
                    selected_k = base_k.gather(1, gather_idx)
                    selected_v = base_v.gather(1, gather_idx)
                    head_k = torch.cat((selected_k, recent_k), dim=1)
                    head_v = torch.cat((selected_v, recent_v), dim=1)
                else:
                    head_k = recent_k
                    head_v = recent_v
                out_k_heads.append(head_k.unsqueeze(1))
                out_v_heads.append(head_v.unsqueeze(1))

            del q_group, k_head, base_k, base_v, recent_k, recent_v, top_indices

        compressed_k = torch.cat(out_k_heads, dim=1).contiguous()
        compressed_v = torch.cat(out_v_heads, dim=1).contiguous()
        compressed_kv_elements += compressed_k.numel() + compressed_v.numel()

        past_key_values.key_cache[layer_idx] = compressed_k
        past_key_values.value_cache[layer_idx] = compressed_v

        del key_full, value_full, query_obs, out_k_heads, out_v_heads
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    state.compressed = True
    state.is_last_chunk = False
    if hasattr(past_key_values, "_seen_tokens"):
        past_key_values._seen_tokens = seq_len

    if original_kv_elements <= 0:
        return 1.0

    real_kv_ratio = compressed_kv_elements / original_kv_elements
    token_ratio = past_key_values.key_cache[0].shape[-2] / max(seq_len, 1)
    print(
        f"  SnapKV128K ratios: token_capacity={token_ratio:.2%}, "
        f"real_native_kv={real_kv_ratio:.2%}"
    )
    return real_kv_ratio
