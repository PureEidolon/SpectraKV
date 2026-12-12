# BUILD_ID: SKV_FIXEDBUF_BASELINES_V6_20260721
"""
H2O fixed-buffer baseline, V6.

Algorithmic behavior retained:
  - initialize prompt heavy-hitter scores from the final score_window queries;
  - keep a fixed Heavy region and a fixed Recent region;
  - accumulate exact decode attention mass per KV head;
  - when the oldest Recent token ages out, compare it against the weakest
    Heavy token for that KV head.

Engineering changes relative to the earlier implementation:
  - preallocate fixed GPU K/V/score buffers;
  - never call DynamicCache.update() after initialization;
  - never rebuild the whole retained cache with topk + gather + contiguous;
  - use a circular Recent region;
  - replace at most one Heavy slot and one Recent slot per KV head per token.

Selecting top-H from the previous H heavy tokens plus one newly eligible token
is exactly equivalent to dropping the minimum of those H+1 candidates. Thus
the per-token Heavy update uses argmin instead of a full topk over the cache.
"""

from __future__ import annotations

import math
import types
from typing import Any, Dict, Optional, Tuple

import torch
from transformers.cache_utils import Cache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

try:
    from flash_attn import flash_attn_func
except ImportError as exc:  # pragma: no cover
    flash_attn_func = None
    _FLASH_ATTN_IMPORT_ERROR = exc
else:
    _FLASH_ATTN_IMPORT_ERROR = None


def _require_flash_attn() -> None:
    if flash_attn_func is None:
        raise RuntimeError(
            "flash_attn_func is required for H2O fixed-buffer V6 prefill"
        ) from _FLASH_ATTN_IMPORT_ERROR


def _require_dynamic_cache(cache: Cache) -> None:
    if not hasattr(cache, "key_cache") or not hasattr(cache, "value_cache"):
        raise TypeError(
            "Expected a Hugging Face DynamicCache exposing key_cache/value_cache."
        )


def _get_llama_layers(model: torch.nn.Module):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError(
        "Cannot locate decoder layers; expected model.model.layers or model.layers."
    )


def _logical_get_seq_length(self: Cache, layer_idx: int = 0) -> int:
    del layer_idx
    return int(getattr(self, "_h2o_fb_logical_len", 0))


def _install_logical_length_tracking(cache: Cache, logical_len: int) -> None:
    cache._h2o_fb_logical_len = int(logical_len)
    cache.get_seq_length = types.MethodType(_logical_get_seq_length, cache)
    cache._seen_tokens = int(logical_len)


def reset_h2o_fixedbuf_state_v6(model: torch.nn.Module) -> None:
    """Clear prompt-query buffers before a new sample."""
    for layer in _get_llama_layers(model):
        attn = layer.self_attn
        for name in (
            "_h2o_fb_prefill_queries",
            "_h2o_fb_prefill_cache_id",
        ):
            if hasattr(attn, name):
                delattr(attn, name)


def configure_h2o_fixedbuf_v6(
    model: torch.nn.Module,
    *,
    score_window: int = 32,
) -> None:
    if int(score_window) <= 0:
        raise ValueError("score_window must be > 0.")
    reset_h2o_fixedbuf_state_v6(model)
    for layer in _get_llama_layers(model):
        layer.self_attn._h2o_fb_score_window = int(score_window)


def _remember_prefill_queries(
    attn_module: torch.nn.Module,
    query_states: torch.Tensor,
    cache: Optional[Cache],
) -> None:
    score_window = max(
        1,
        int(getattr(attn_module, "_h2o_fb_score_window", 32)),
    )
    cache_id = id(cache) if cache is not None else None

    if getattr(attn_module, "_h2o_fb_prefill_cache_id", None) != cache_id:
        attn_module._h2o_fb_prefill_queries = None
        attn_module._h2o_fb_prefill_cache_id = cache_id

    previous = getattr(attn_module, "_h2o_fb_prefill_queries", None)
    current = query_states.detach()
    merged = (
        current
        if previous is None
        else torch.cat([previous, current], dim=2)
    )
    attn_module._h2o_fb_prefill_queries = (
        merged[:, :, -score_window:, :].contiguous()
    )


@torch.no_grad()
def _window_attention_mass(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    scale: float,
    query_chunk_size: int,
) -> torch.Tensor:
    """
    query_states: [B, Hq, W, D]
    key_states:   [B, Hkv, L, D]
    return:       [B, Hkv, L], float32
    """
    bsz, num_q_heads, window, head_dim = query_states.shape
    _, num_kv_heads, seq_len, _ = key_states.shape

    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads={num_q_heads} is not divisible by "
            f"num_kv_heads={num_kv_heads}"
        )

    groups = num_q_heads // num_kv_heads
    q_grouped = query_states.reshape(
        bsz, num_kv_heads, groups, window, head_dim
    )
    result = torch.zeros(
        bsz,
        num_kv_heads,
        seq_len,
        dtype=torch.float32,
        device=key_states.device,
    )

    first_query_pos = seq_len - window
    key_positions = torch.arange(seq_len, device=key_states.device)
    chunk_size = max(1, int(query_chunk_size))

    for kv_head in range(num_kv_heads):
        k_head = key_states[:, kv_head]       # [B, L, D]
        q_head = q_grouped[:, kv_head]        # [B, G, W, D]

        for start in range(0, window, chunk_size):
            end = min(start + chunk_size, window)
            q_chunk = q_head[:, :, start:end]  # [B, G, C, D]

            logits = torch.einsum(
                "bgcd,bld->bgcl",
                q_chunk,
                k_head,
            ).float()
            logits.mul_(float(scale))

            query_positions = torch.arange(
                first_query_pos + start,
                first_query_pos + end,
                device=key_states.device,
            )
            causal_mask = (
                key_positions.unsqueeze(0)
                > query_positions.unsqueeze(1)
            )
            logits.masked_fill_(
                causal_mask.unsqueeze(0).unsqueeze(0),
                torch.finfo(logits.dtype).min,
            )

            probs = torch.softmax(logits, dim=-1)
            result[:, kv_head] += probs.sum(dim=(1, 2))
            del logits, probs

    return result


def _batched_head_gather(
    tensor: torch.Tensor,
    indices: torch.LongTensor,
) -> torch.Tensor:
    expanded = indices.unsqueeze(-1).expand(
        -1, -1, -1, tensor.shape[-1]
    )
    return torch.gather(tensor, dim=2, index=expanded)


def _initial_h2o_indices(
    scores: torch.Tensor,
    *,
    heavy_size: int,
    recent_size: int,
) -> torch.LongTensor:
    bsz, num_kv_heads, seq_len = scores.shape
    historical_end = seq_len - int(recent_size)
    heavy_size = min(max(int(heavy_size), 0), historical_end)

    pieces = []
    if heavy_size > 0:
        heavy = torch.topk(
            scores[:, :, :historical_end],
            k=heavy_size,
            dim=-1,
            largest=True,
            sorted=False,
        ).indices
        # Deterministic physical layout; order does not affect q_len=1 attention.
        heavy = torch.sort(heavy, dim=-1).values
        pieces.append(heavy)

    recent = torch.arange(
        historical_end,
        seq_len,
        dtype=torch.long,
        device=scores.device,
    ).view(1, 1, recent_size).expand(bsz, num_kv_heads, -1)
    pieces.append(recent)
    return torch.cat(pieces, dim=-1)


@torch.no_grad()
def initialize_h2o_fixedbuf_v6(
    model: torch.nn.Module,
    past_key_values: Cache,
    *,
    heavy_ratio: float = 0.10,
    recent_ratio: float = 0.10,
    score_window: int = 32,
    score_query_chunk_size: int = 8,
) -> Dict[str, int | float]:
    """Build fixed Heavy/Recent GPU buffers from the completed prompt."""
    _require_flash_attn()
    _require_dynamic_cache(past_key_values)

    if heavy_ratio < 0.0 or recent_ratio < 0.0:
        raise ValueError("heavy_ratio and recent_ratio must be non-negative.")
    if not 0.0 < heavy_ratio + recent_ratio <= 1.0:
        raise ValueError(
            "heavy_ratio + recent_ratio must be in (0, 1]."
        )
    if int(score_window) <= 0:
        raise ValueError("score_window must be > 0.")
    if int(score_query_chunk_size) <= 0:
        raise ValueError("score_query_chunk_size must be > 0.")
    if len(past_key_values.key_cache) == 0:
        raise ValueError("Cannot initialize from an empty cache.")

    prompt_len = int(past_key_values.key_cache[0].shape[-2])
    if prompt_len <= 0:
        raise ValueError("Cannot initialize from an empty prompt cache.")

    heavy_size = int(prompt_len * float(heavy_ratio))
    recent_size = int(prompt_len * float(recent_ratio))
    capacity = min(prompt_len, heavy_size + recent_size)
    if capacity < 1:
        capacity = 1

    # One recent slot is required to admit each newly generated token.
    recent_size = max(1, min(recent_size, capacity))
    heavy_size = capacity - recent_size

    layers = _get_llama_layers(model)
    if len(layers) != len(past_key_values.key_cache):
        raise RuntimeError(
            f"Model has {len(layers)} layers but cache has "
            f"{len(past_key_values.key_cache)} layers."
        )

    k_buffers = []
    v_buffers = []
    score_buffers = []

    for layer_idx, layer in enumerate(layers):
        full_k = past_key_values.key_cache[layer_idx]
        full_v = past_key_values.value_cache[layer_idx]
        if int(full_k.shape[-2]) != prompt_len:
            raise RuntimeError(
                "All layers must contain the full prompt before H2O install."
            )

        attn = layer.self_attn
        queries = getattr(attn, "_h2o_fb_prefill_queries", None)
        if queries is None:
            raise RuntimeError(
                f"Layer {layer_idx} has no saved H2O prefill queries."
            )

        queries = queries[
            :, :, -min(int(score_window), int(queries.shape[2])):, :
        ]
        scale = float(
            getattr(
                attn,
                "scaling",
                1.0 / math.sqrt(attn.head_dim),
            )
        )
        scores = _window_attention_mass(
            query_states=queries,
            key_states=full_k,
            scale=scale,
            query_chunk_size=score_query_chunk_size,
        )

        indices = _initial_h2o_indices(
            scores,
            heavy_size=heavy_size,
            recent_size=recent_size,
        )
        compact_k = _batched_head_gather(full_k, indices)
        compact_v = _batched_head_gather(full_v, indices)
        compact_scores = torch.gather(scores, dim=2, index=indices)

        # One extra temporary slot allows attention over:
        # previous capacity tokens + current token
        # before the oldest Recent token is promoted/discarded.
        bsz, num_kv_heads, _, head_dim = compact_k.shape
        k_buffer = torch.empty(
            bsz,
            num_kv_heads,
            capacity + 1,
            head_dim,
            dtype=compact_k.dtype,
            device=compact_k.device,
        )
        v_buffer = torch.empty_like(k_buffer)
        score_buffer = torch.zeros(
            bsz,
            num_kv_heads,
            capacity + 1,
            dtype=torch.float32,
            device=compact_k.device,
        )
        k_buffer[:, :, :capacity].copy_(compact_k)
        v_buffer[:, :, :capacity].copy_(compact_v)
        score_buffer[:, :, :capacity].copy_(compact_scores)

        k_buffers.append(k_buffer)
        v_buffers.append(v_buffer)
        score_buffers.append(score_buffer)

        delattr(attn, "_h2o_fb_prefill_queries")
        past_key_values.key_cache[layer_idx] = full_k[:, :, :0, :]
        past_key_values.value_cache[layer_idx] = full_v[:, :, :0, :]

    past_key_values._h2o_fb_initialized = True
    past_key_values._h2o_fb_prompt_len = int(prompt_len)
    past_key_values._h2o_fb_capacity = int(capacity)
    past_key_values._h2o_fb_heavy_size = int(heavy_size)
    past_key_values._h2o_fb_recent_size = int(recent_size)
    past_key_values._h2o_fb_next_recent_slot = int(heavy_size)
    past_key_values._h2o_fb_k_cache = k_buffers
    past_key_values._h2o_fb_v_cache = v_buffers
    past_key_values._h2o_fb_scores = score_buffers
    _install_logical_length_tracking(past_key_values, prompt_len)

    return {
        "prompt_len": int(prompt_len),
        "capacity": int(capacity),
        "heavy_size": int(heavy_size),
        "recent_size": int(recent_size),
        "score_window": int(score_window),
        "physical_ratio": float(capacity / prompt_len),
    }


@torch.no_grad()
def _grouped_decode_attention_and_mass(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact q_len=1 GQA attention and attention mass per KV head."""
    bsz, num_q_heads, q_len, head_dim = query_states.shape
    _, num_kv_heads, _, _ = key_states.shape
    if q_len != 1:
        raise ValueError("H2O fixed-buffer V6 requires q_len=1.")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads={num_q_heads} is not divisible by "
            f"num_kv_heads={num_kv_heads}."
        )

    groups = num_q_heads // num_kv_heads
    q_grouped = query_states.reshape(
        bsz, num_kv_heads, groups, 1, head_dim
    )

    logits = torch.einsum(
        "bhgqd,bhkd->bhgqk",
        q_grouped,
        key_states,
    ).float()
    logits.mul_(float(scale))
    probs = torch.softmax(logits, dim=-1)

    output = torch.einsum(
        "bhgqk,bhkd->bhgqd",
        probs.to(dtype=value_states.dtype),
        value_states,
    ).reshape(bsz, num_q_heads, 1, head_dim)

    mass = probs.sum(dim=2).squeeze(2)
    return output, mass


def _promote_aged_recent_candidate(
    *,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    scores: torch.Tensor,
    candidate_slot: int,
    heavy_size: int,
) -> None:
    """
    Update Heavy slots in-place.

    Previous Heavy slots already contain the top-H eligible historical tokens.
    Only the oldest Recent token becomes newly eligible, so the new top-H set
    is obtained by replacing the weakest Heavy slot when the candidate wins.
    """
    if heavy_size <= 0:
        return

    heavy_scores = scores[:, :, :heavy_size]
    min_scores, min_indices = heavy_scores.min(dim=2)

    candidate_scores = scores[:, :, candidate_slot]
    replace = candidate_scores > min_scores

    gather_index = min_indices.unsqueeze(-1).unsqueeze(-1).expand(
        -1, -1, 1, k_buffer.shape[-1]
    )
    old_k = torch.gather(
        k_buffer[:, :, :heavy_size],
        dim=2,
        index=gather_index,
    ).squeeze(2)
    old_v = torch.gather(
        v_buffer[:, :, :heavy_size],
        dim=2,
        index=gather_index,
    ).squeeze(2)

    candidate_k = k_buffer[:, :, candidate_slot]
    candidate_v = v_buffer[:, :, candidate_slot]

    new_k = torch.where(replace.unsqueeze(-1), candidate_k, old_k)
    new_v = torch.where(replace.unsqueeze(-1), candidate_v, old_v)
    new_scores = torch.where(replace, candidate_scores, min_scores)

    scatter_index = min_indices.unsqueeze(-1).unsqueeze(-1).expand(
        -1, -1, 1, k_buffer.shape[-1]
    )
    k_buffer[:, :, :heavy_size].scatter_(
        2, scatter_index, new_k.unsqueeze(2)
    )
    v_buffer[:, :, :heavy_size].scatter_(
        2, scatter_index, new_v.unsqueeze(2)
    )
    scores[:, :, :heavy_size].scatter_(
        2, min_indices.unsqueeze(-1), new_scores.unsqueeze(-1)
    )


@torch.no_grad()
def h2o_fixedbuf_attention_forward_v6(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    **kwargs: Any,
) -> Tuple[torch.Tensor, None, Optional[Cache]]:
    """Llama attention for fixed-buffer H2O V6."""
    del attention_mask, output_attentions, use_cache, kwargs
    _require_flash_attn()

    bsz, q_len, _ = hidden_states.size()
    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    query_states = query_states.view(
        bsz, q_len, self.num_heads, self.head_dim
    ).transpose(1, 2)
    key_states = key_states.view(
        bsz, q_len, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)
    value_states = value_states.view(
        bsz, q_len, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)

    if position_embeddings is None:
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(
        query_states, key_states, cos, sin
    )

    initialized = bool(
        past_key_value is not None
        and getattr(past_key_value, "_h2o_fb_initialized", False)
    )

    if not initialized:
        _remember_prefill_queries(self, query_states, past_key_value)
        if past_key_value is not None:
            cache_kwargs = {
                "sin": sin,
                "cos": cos,
                "cache_position": cache_position,
            }
            key_states, value_states = past_key_value.update(
                key_states,
                value_states,
                self.layer_idx,
                cache_kwargs,
            )

        attn_output = flash_attn_func(
            query_states.transpose(1, 2),
            key_states.transpose(1, 2),
            value_states.transpose(1, 2),
            causal=(q_len > 1),
        ).transpose(1, 2)
    else:
        if q_len != 1:
            raise RuntimeError(
                "H2O fixed-buffer V6 supports q_len=1 only "
                "after initialization."
            )

        layer_idx = int(self.layer_idx)
        capacity = int(past_key_value._h2o_fb_capacity)
        temp_slot = capacity
        recent_slot = int(
            past_key_value._h2o_fb_next_recent_slot
        )
        heavy_size = int(past_key_value._h2o_fb_heavy_size)

        k_buffer = past_key_value._h2o_fb_k_cache[layer_idx]
        v_buffer = past_key_value._h2o_fb_v_cache[layer_idx]
        scores = past_key_value._h2o_fb_scores[layer_idx]

        # Stage current token in the one extra slot.
        k_buffer[:, :, temp_slot:temp_slot + 1].copy_(key_states)
        v_buffer[:, :, temp_slot:temp_slot + 1].copy_(value_states)
        scores[:, :, temp_slot].zero_()

        scale = float(
            getattr(
                self,
                "scaling",
                1.0 / math.sqrt(self.head_dim),
            )
        )
        attn_output, attention_mass = (
            _grouped_decode_attention_and_mass(
                query_states,
                k_buffer,
                v_buffer,
                scale,
            )
        )
        scores.add_(attention_mass)

        # The oldest Recent token becomes eligible for Heavy. Update at most
        # one Heavy slot per KV head, then overwrite that Recent slot with the
        # current token. No full-cache topk/gather/reallocation is performed.
        _promote_aged_recent_candidate(
            k_buffer=k_buffer,
            v_buffer=v_buffer,
            scores=scores,
            candidate_slot=recent_slot,
            heavy_size=heavy_size,
        )

        k_buffer[:, :, recent_slot].copy_(k_buffer[:, :, temp_slot])
        v_buffer[:, :, recent_slot].copy_(v_buffer[:, :, temp_slot])
        scores[:, :, recent_slot].copy_(scores[:, :, temp_slot])
        scores[:, :, temp_slot].zero_()

        if layer_idx == len(past_key_value._h2o_fb_k_cache) - 1:
            recent_size = int(
                past_key_value._h2o_fb_recent_size
            )
            offset = recent_slot - heavy_size
            past_key_value._h2o_fb_next_recent_slot = (
                heavy_size + (offset + 1) % recent_size
            )
            past_key_value._h2o_fb_logical_len += 1
            past_key_value._seen_tokens = int(
                past_key_value._h2o_fb_logical_len
            )

    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, q_len, -1)
    attn_output = self.o_proj(attn_output)
    return attn_output, None, past_key_value


def get_h2o_fixedbuf_stats_v6(
    past_key_values: Cache,
) -> Dict[str, int | float]:
    if not getattr(past_key_values, "_h2o_fb_initialized", False):
        raise RuntimeError("H2O fixed-buffer V6 is not initialized.")
    return {
        "prompt_len": int(past_key_values._h2o_fb_prompt_len),
        "capacity": int(past_key_values._h2o_fb_capacity),
        "heavy_size": int(past_key_values._h2o_fb_heavy_size),
        "recent_size": int(past_key_values._h2o_fb_recent_size),
        "logical_len": int(past_key_values._h2o_fb_logical_len),
        "physical_ratio": float(
            past_key_values._h2o_fb_capacity
            / past_key_values._h2o_fb_prompt_len
        ),
    }


# ---------------------------------------------------------------------------
# Canonical project API
# ---------------------------------------------------------------------------
h2o_attention_forward = h2o_fixedbuf_attention_forward_v6
configure_h2o = configure_h2o_fixedbuf_v6
initialize_h2o_cache = initialize_h2o_fixedbuf_v6
reset_h2o_state = reset_h2o_fixedbuf_state_v6
get_h2o_stats = get_h2o_fixedbuf_stats_v6

__all__ = [
    "h2o_attention_forward",
    "configure_h2o",
    "initialize_h2o_cache",
    "reset_h2o_state",
    "get_h2o_stats",
]
