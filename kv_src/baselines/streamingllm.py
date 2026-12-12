# BUILD_ID: SKV_FIXEDBUF_BASELINES_V6_20260721
"""
StreamingLLM fixed-buffer baseline, V6.

Compared with the earlier physically bounded implementation, this version:
  - preallocates a fixed GPU KV buffer after prompt prefill;
  - keeps sink slots fixed and maintains recent tokens with a circular buffer;
  - writes only the new token at every decode step;
  - does not call DynamicCache.update(), index_select(), repeat_kv(), or
    contiguous() on the whole retained cache during decode;
  - directly uses FlashAttention with native GQA KV heads.

The token order inside the circular recent buffer may become non-chronological.
For q_len=1 decode this is mathematically harmless because K vectors already
contain their absolute RoPE positions and causal masking is unnecessary once
the cache contains only past/current tokens.
"""

from __future__ import annotations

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
            "flash_attn_func is required for StreamingLLM fixed-buffer V6"
        ) from _FLASH_ATTN_IMPORT_ERROR


def _require_dynamic_cache(cache: Cache) -> None:
    if not hasattr(cache, "key_cache") or not hasattr(cache, "value_cache"):
        raise TypeError(
            "Expected a Hugging Face DynamicCache exposing key_cache/value_cache."
        )


def _logical_get_seq_length(self: Cache, layer_idx: int = 0) -> int:
    del layer_idx
    return int(getattr(self, "_sllm_fb_logical_len", 0))


def _install_logical_length_tracking(cache: Cache, logical_len: int) -> None:
    cache._sllm_fb_logical_len = int(logical_len)
    cache.get_seq_length = types.MethodType(_logical_get_seq_length, cache)
    cache._seen_tokens = int(logical_len)


def _get_physical_prompt_len(cache: Cache, layer_idx: int = 0) -> int:
    _require_dynamic_cache(cache)
    if layer_idx >= len(cache.key_cache):
        return 0
    key = cache.key_cache[layer_idx]
    if key is None or key.numel() == 0:
        return 0
    return int(key.shape[-2])


def _sink_recent_indices(
    *,
    prompt_len: int,
    sink_size: int,
    capacity: int,
    device: torch.device,
) -> torch.LongTensor:
    sink_size = min(max(int(sink_size), 0), int(prompt_len))
    capacity = min(max(int(capacity), 1), int(prompt_len))
    recent_size = capacity - sink_size
    if recent_size <= 0:
        raise ValueError(
            "StreamingLLM fixed-buffer V6 requires at least one recent slot."
        )

    parts = []
    if sink_size > 0:
        parts.append(
            torch.arange(sink_size, dtype=torch.long, device=device)
        )
    parts.append(
        torch.arange(
            prompt_len - recent_size,
            prompt_len,
            dtype=torch.long,
            device=device,
        )
    )
    indices = torch.cat(parts, dim=0)
    if int(indices.numel()) != capacity:
        raise RuntimeError(
            f"Unexpected selected length: got={indices.numel()}, "
            f"expected={capacity}"
        )
    return indices


@torch.no_grad()
def install_streamingllm_fixedbuf_v6(
    past_key_values: Cache,
    *,
    sink_size: int = 4,
    budget_ratio: float = 0.20,
) -> Dict[str, int | float]:
    """
    Convert the completed full-prompt DynamicCache into a fixed GPU ring buffer.

    The stable physical cache length is exactly:
        max(sink_size + 1, int(prompt_len * budget_ratio))
    capped by prompt_len.
    """
    _require_flash_attn()
    _require_dynamic_cache(past_key_values)

    if not 0.0 < float(budget_ratio) <= 1.0:
        raise ValueError(
            f"budget_ratio must be in (0, 1], got {budget_ratio}"
        )
    if int(sink_size) < 0:
        raise ValueError(f"sink_size must be >= 0, got {sink_size}")
    if len(past_key_values.key_cache) == 0:
        raise ValueError("Cannot install on an empty cache.")

    prompt_len = _get_physical_prompt_len(past_key_values, 0)
    if prompt_len <= 0:
        raise ValueError("Cannot install on an empty prompt cache.")

    sink_size = min(int(sink_size), prompt_len)
    capacity = max(sink_size + 1, int(prompt_len * float(budget_ratio)))
    capacity = min(capacity, prompt_len)
    recent_size = capacity - sink_size
    if recent_size <= 0:
        raise ValueError("At least one recent slot is required.")

    selected = _sink_recent_indices(
        prompt_len=prompt_len,
        sink_size=sink_size,
        capacity=capacity,
        device=past_key_values.key_cache[0].device,
    )

    k_buffers = []
    v_buffers = []
    for layer_idx in range(len(past_key_values.key_cache)):
        full_k = past_key_values.key_cache[layer_idx]
        full_v = past_key_values.value_cache[layer_idx]

        if int(full_k.shape[-2]) != prompt_len:
            raise RuntimeError(
                "All layers must contain the complete prompt before install: "
                f"layer0={prompt_len}, layer{layer_idx}={full_k.shape[-2]}"
            )

        compact_k = (
            full_k.index_select(2, selected)
            .transpose(1, 2)
            .contiguous()
        )
        compact_v = (
            full_v.index_select(2, selected)
            .transpose(1, 2)
            .contiguous()
        )
        k_buffers.append(compact_k)
        v_buffers.append(compact_v)

        # Release the full prompt DynamicCache storage.
        past_key_values.key_cache[layer_idx] = full_k[:, :, :0, :]
        past_key_values.value_cache[layer_idx] = full_v[:, :, :0, :]

    past_key_values._sllm_fb_initialized = True
    past_key_values._sllm_fb_prompt_len = int(prompt_len)
    past_key_values._sllm_fb_capacity = int(capacity)
    past_key_values._sllm_fb_sink_size = int(sink_size)
    past_key_values._sllm_fb_recent_size = int(recent_size)
    past_key_values._sllm_fb_next_recent_slot = int(sink_size)
    past_key_values._sllm_fb_k_cache = k_buffers
    past_key_values._sllm_fb_v_cache = v_buffers
    _install_logical_length_tracking(past_key_values, prompt_len)

    return {
        "prompt_len": int(prompt_len),
        "capacity": int(capacity),
        "sink_size": int(sink_size),
        "recent_size": int(recent_size),
        "physical_ratio": float(capacity / prompt_len),
    }


@torch.no_grad()
def streamingllm_fixedbuf_attention_forward_v6(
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
    """Llama attention for fixed-buffer StreamingLLM V6."""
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
        and getattr(past_key_value, "_sllm_fb_initialized", False)
    )

    if not initialized:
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
                "StreamingLLM fixed-buffer V6 supports q_len=1 only "
                "after installation."
            )

        layer_idx = int(self.layer_idx)
        k_buffer = past_key_value._sllm_fb_k_cache[layer_idx]
        v_buffer = past_key_value._sllm_fb_v_cache[layer_idx]
        write_slot = int(past_key_value._sllm_fb_next_recent_slot)

        # One-token in-place overwrite; no DynamicCache growth and no
        # full-cache index_select/contiguous reconstruction.
        k_buffer[:, write_slot:write_slot + 1].copy_(
            key_states.transpose(1, 2)
        )
        v_buffer[:, write_slot:write_slot + 1].copy_(
            value_states.transpose(1, 2)
        )

        # Native FlashAttention GQA: Hq may be a multiple of Hkv.
        # q_len=1 and the cache contains no future tokens, so causal=False.
        attn_output = flash_attn_func(
            query_states.transpose(1, 2),
            k_buffer,
            v_buffer,
            causal=False,
        ).transpose(1, 2)

        if layer_idx == len(past_key_value._sllm_fb_k_cache) - 1:
            sink_size = int(past_key_value._sllm_fb_sink_size)
            recent_size = int(past_key_value._sllm_fb_recent_size)
            offset = write_slot - sink_size
            past_key_value._sllm_fb_next_recent_slot = (
                sink_size + (offset + 1) % recent_size
            )
            past_key_value._sllm_fb_logical_len += 1
            past_key_value._seen_tokens = int(
                past_key_value._sllm_fb_logical_len
            )

    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, q_len, -1)
    attn_output = self.o_proj(attn_output)
    return attn_output, None, past_key_value


def get_streamingllm_fixedbuf_stats_v6(
    past_key_values: Cache,
) -> Dict[str, int | float]:
    if not getattr(past_key_values, "_sllm_fb_initialized", False):
        raise RuntimeError("StreamingLLM fixed-buffer V6 is not installed.")
    return {
        "prompt_len": int(past_key_values._sllm_fb_prompt_len),
        "capacity": int(past_key_values._sllm_fb_capacity),
        "sink_size": int(past_key_values._sllm_fb_sink_size),
        "recent_size": int(past_key_values._sllm_fb_recent_size),
        "logical_len": int(past_key_values._sllm_fb_logical_len),
        "physical_ratio": float(
            past_key_values._sllm_fb_capacity
            / past_key_values._sllm_fb_prompt_len
        ),
    }


# ---------------------------------------------------------------------------
# Canonical project API
# ---------------------------------------------------------------------------
streamingllm_attention_forward = streamingllm_fixedbuf_attention_forward_v6
trim_kv_cache = install_streamingllm_fixedbuf_v6
get_streamingllm_stats = get_streamingllm_fixedbuf_stats_v6

__all__ = [
    "streamingllm_attention_forward",
    "trim_kv_cache",
    "get_streamingllm_stats",
]
