# BUILD_ID: SKV_ADAKV_CHUNKED_V1_20260721
"""
Ada-SnapKV adapted for SpectraKV's 4096-token chunk prefill.

Algorithmic source:
  Ada-KV official implementation (MIT License):
  https://github.com/FFY0/AdaKV

Key adaptation:
  - every prompt chunk first builds the complete Hugging Face DynamicCache;
  - each layer only keeps the last observation-window post-RoPE queries;
  - after the final prompt chunk, Ada-SnapKV scoring and head-wise allocation
    run exactly once against the complete prompt KV cache;
  - the selected per-head caches are stored in a flattened variable-length
    layout and decoded with flash_attn_varlen_func.

The optional official tiny_api_cuda extension is used when available. A
semantically equivalent PyTorch fallback is included, so correctness testing
does not require compiling the extension.

Current scope:
  - Llama-style attention modules;
  - batch size 1;
  - GQA-aware allocation over the real KV heads;
  - greedy q_len=1 decode after installation.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

try:
    from flash_attn import flash_attn_func, flash_attn_varlen_func
except ImportError as exc:  # pragma: no cover
    flash_attn_func = None
    flash_attn_varlen_func = None
    _FLASH_ATTN_IMPORT_ERROR = exc
else:
    _FLASH_ATTN_IMPORT_ERROR = None


def _require_flash_attn() -> None:
    if flash_attn_func is None or flash_attn_varlen_func is None:
        raise RuntimeError(
            "Ada-SnapKV requires flash_attn_func and "
            "flash_attn_varlen_func."
        ) from _FLASH_ATTN_IMPORT_ERROR


def _get_llama_layers(model: torch.nn.Module):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError(
        "Cannot locate decoder layers; expected model.model.layers "
        "or model.layers."
    )


def _require_dynamic_cache(cache: Cache) -> None:
    if not hasattr(cache, "key_cache") or not hasattr(cache, "value_cache"):
        raise TypeError(
            "Expected a Hugging Face DynamicCache exposing "
            "key_cache/value_cache during prompt prefill."
        )


def _load_tiny_cuda():
    try:
        from tiny_api_cuda import update_flatten_view
    except Exception:
        return None
    return update_flatten_view


@dataclass
class AdaKVLayerMeta:
    """Variable-length metadata for one decoder layer."""

    head_lens: torch.Tensor
    head_lens_list: List[int]
    cu_klen: torch.Tensor
    cu_qlen: torch.Tensor
    cu_offset: torch.Tensor
    max_seqlen_k: int
    klen_sum: int
    num_kv_heads: int
    num_query_groups: int

    @classmethod
    def from_lengths(
        cls,
        lengths: Sequence[int],
        *,
        num_query_groups: int,
        device: torch.device,
    ) -> "AdaKVLayerMeta":
        lens_list = [int(x) for x in lengths]
        if not lens_list or min(lens_list) <= 0:
            raise ValueError(f"Invalid Ada-KV head lengths: {lens_list}")

        head_lens = torch.tensor(
            lens_list,
            dtype=torch.int32,
            device=device,
        )
        cumulative = torch.cumsum(
            head_lens,
            dim=0,
            dtype=torch.int32,
        )
        starts = cumulative - head_lens
        total = int(sum(lens_list))
        cu_klen = torch.cat(
            [
                starts,
                torch.tensor(
                    [total],
                    dtype=torch.int32,
                    device=device,
                ),
            ],
            dim=0,
        )

        num_kv_heads = len(lens_list)
        q_lens = torch.ones(
            num_kv_heads,
            dtype=torch.int32,
            device=device,
        )
        q_cumulative = torch.cumsum(
            q_lens,
            dim=0,
            dtype=torch.int32,
        )
        q_starts = q_cumulative - q_lens
        cu_qlen = torch.cat(
            [
                q_starts,
                torch.tensor(
                    [num_kv_heads],
                    dtype=torch.int32,
                    device=device,
                ),
            ],
            dim=0,
        )
        cu_offset = torch.arange(
            0,
            num_kv_heads + 1,
            dtype=torch.int32,
            device=device,
        )

        return cls(
            head_lens=head_lens,
            head_lens_list=lens_list,
            cu_klen=cu_klen,
            cu_qlen=cu_qlen,
            cu_offset=cu_offset,
            max_seqlen_k=max(lens_list),
            klen_sum=total,
            num_kv_heads=num_kv_heads,
            num_query_groups=int(num_query_groups),
        )

    def advance_one_token_per_head(self) -> None:
        self.head_lens.add_(1)
        self.cu_klen.add_(self.cu_offset)
        self.max_seqlen_k += 1
        self.klen_sum += self.num_kv_heads
        self.head_lens_list = [x + 1 for x in self.head_lens_list]


class AdaKVFlattenedCache(Cache):
    """
    Flattened variable-length cache.

    Each layer stores:
        [head0 tokens | head1 tokens | ... | head(Hkv-1) tokens, D]

    The prompt is compressed once. Generated tokens are appended to every KV
    head, matching the official Ada-KV decode semantics.
    """

    def __init__(
        self,
        *,
        key_cache: List[torch.Tensor],
        value_cache: List[torch.Tensor],
        layer_meta: List[AdaKVLayerMeta],
        prompt_len: int,
        physical_prompt_ratio: float,
        decode_backend: str = "auto",
    ) -> None:
        super().__init__()

        if decode_backend not in {"auto", "cuda", "torch"}:
            raise ValueError(
                "decode_backend must be one of: auto, cuda, torch"
            )
        if not (
            len(key_cache)
            == len(value_cache)
            == len(layer_meta)
        ):
            raise ValueError("Ada-KV layer lists have inconsistent lengths.")

        self.key_cache = key_cache
        self.value_cache = value_cache
        self.layer_meta = layer_meta

        self._adakv_installed = True
        self._adakv_prompt_len = int(prompt_len)
        self._adakv_logical_len = int(prompt_len)
        self._adakv_physical_prompt_ratio = float(
            physical_prompt_ratio
        )
        self._seen_tokens = int(prompt_len)

        self._adakv_requested_backend = str(decode_backend)
        self._adakv_cuda_update = _load_tiny_cuda()
        if decode_backend == "cuda" and self._adakv_cuda_update is None:
            raise RuntimeError(
                "--adakv_decode_backend cuda was requested, but "
                "tiny_api_cuda is not installed."
            )
        if decode_backend == "torch":
            self._adakv_active_backend = "torch"
        elif self._adakv_cuda_update is not None:
            self._adakv_active_backend = "cuda"
        else:
            self._adakv_active_backend = "torch"

        self._adakv_warned_cuda_fallback = False

    def __len__(self) -> int:
        return len(self.key_cache)

    def __iter__(self):
        for layer_idx in range(len(self)):
            yield (
                self.key_cache[layer_idx],
                self.value_cache[layer_idx],
            )

    def __getitem__(self, layer_idx: int):
        if layer_idx < 0 or layer_idx >= len(self):
            raise KeyError(
                f"Cache has {len(self)} layers; requested {layer_idx}."
            )
        return (
            self.key_cache[layer_idx],
            self.value_cache[layer_idx],
        )

    @property
    def seen_tokens(self) -> int:
        return int(self._adakv_logical_len)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        del layer_idx
        return int(self._adakv_logical_len)

    def get_usable_length(
        self,
        new_seq_length: int,
        layer_idx: int = 0,
    ) -> int:
        del new_seq_length, layer_idx
        return int(self._adakv_logical_len)

    def get_max_length(self) -> Optional[int]:
        return None

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        if int(beam_idx.numel()) != 1 or int(beam_idx.item()) != 0:
            raise NotImplementedError(
                "Ada-SnapKV chunked V1 supports batch size 1 and "
                "does not support beam-search cache reordering."
            )

    def to_legacy_cache(self):
        return tuple(
            (self.key_cache[i], self.value_cache[i])
            for i in range(len(self.key_cache))
        )

    def _append_with_torch(
        self,
        cache: torch.Tensor,
        states: torch.Tensor,
        meta: AdaKVLayerMeta,
    ) -> torch.Tensor:
        # cache:  [sum(head_lens), D]
        # states: [1, Hkv, 1, D]
        if (
            states.dim() != 4
            or states.shape[0] != 1
            or states.shape[2] != 1
        ):
            raise ValueError(
                "Ada-KV decode expects states shaped [1, Hkv, 1, D], "
                f"got {tuple(states.shape)}"
            )

        parts: List[torch.Tensor] = []
        offset = 0
        for head_idx, head_len in enumerate(meta.head_lens_list):
            old_part = cache[offset:offset + head_len]
            new_state = states[0, head_idx, 0].unsqueeze(0)
            parts.append(torch.cat([old_part, new_state], dim=0))
            offset += head_len

        if offset != int(cache.shape[0]):
            raise RuntimeError(
                f"Flattened cache metadata mismatch: metadata={offset}, "
                f"tensor={cache.shape[0]}"
            )
        return torch.cat(parts, dim=0)

    def _append_one_layer(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        meta = self.layer_meta[layer_idx]
        old_k = self.key_cache[layer_idx]
        old_v = self.value_cache[layer_idx]

        use_cuda = (
            self._adakv_active_backend == "cuda"
            and self._adakv_cuda_update is not None
            and old_k.is_cuda
        )

        if use_cuda:
            try:
                new_k = self._adakv_cuda_update(
                    old_k.view(-1, old_k.shape[-1]),
                    key_states.view(-1, key_states.shape[-1]),
                    meta.head_lens,
                    meta.cu_klen,
                )
                new_v = self._adakv_cuda_update(
                    old_v.view(-1, old_v.shape[-1]),
                    value_states.view(-1, value_states.shape[-1]),
                    meta.head_lens,
                    meta.cu_klen,
                )
            except Exception as exc:
                if self._adakv_requested_backend == "cuda":
                    raise
                self._adakv_active_backend = "torch"
                if not self._adakv_warned_cuda_fallback:
                    warnings.warn(
                        "tiny_api_cuda failed at runtime; falling back "
                        f"to the PyTorch flattened-cache update: {exc}"
                    )
                    self._adakv_warned_cuda_fallback = True
                new_k = self._append_with_torch(
                    old_k, key_states, meta
                )
                new_v = self._append_with_torch(
                    old_v, value_states, meta
                )
        else:
            new_k = self._append_with_torch(
                old_k, key_states, meta
            )
            new_v = self._append_with_torch(
                old_v, value_states, meta
            )

        self.key_cache[layer_idx] = new_k
        self.value_cache[layer_idx] = new_v
        meta.advance_one_token_per_head()

        if layer_idx == len(self.key_cache) - 1:
            self._adakv_logical_len += 1
            self._seen_tokens = int(self._adakv_logical_len)

        return new_k, new_v

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del cache_kwargs
        return self._append_one_layer(
            key_states,
            value_states,
            int(layer_idx),
        )


def reset_adakv_state(model: torch.nn.Module) -> None:
    """Clear per-sample rolling observation-query state."""
    for layer in _get_llama_layers(model):
        attn = layer.self_attn
        for name in (
            "_adakv_last_queries",
            "_adakv_query_cache_id",
        ):
            if hasattr(attn, name):
                delattr(attn, name)


def configure_adakv(
    model: torch.nn.Module,
    *,
    window_size: int = 32,
    budget_ratio: float = 0.20,
    kernel_size: int = 7,
    pooling: str = "maxpool",
    floor_alpha: float = 0.20,
    gqa_func: str = "mean",
    score_query_chunk_size: int = 8,
    skip_layers: int = 0,
    decode_backend: str = "auto",
) -> None:
    """Configure all patched attention modules for one new sample."""
    if int(window_size) <= 0:
        raise ValueError("window_size must be > 0.")
    if not 0.0 < float(budget_ratio) <= 1.0:
        raise ValueError("budget_ratio must be in (0, 1].")
    if int(kernel_size) <= 0 or int(kernel_size) % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")
    if pooling not in {"maxpool", "avgpool"}:
        raise ValueError("pooling must be maxpool or avgpool.")
    if not 0.0 <= float(floor_alpha) <= 1.0:
        raise ValueError("floor_alpha must be in [0, 1].")
    if gqa_func not in {"mean", "max"}:
        raise ValueError("gqa_func must be mean or max.")
    if int(score_query_chunk_size) <= 0:
        raise ValueError("score_query_chunk_size must be > 0.")
    if int(skip_layers) < 0:
        raise ValueError("skip_layers must be >= 0.")
    if decode_backend not in {"auto", "cuda", "torch"}:
        raise ValueError(
            "decode_backend must be one of auto, cuda, torch."
        )

    reset_adakv_state(model)

    for layer in _get_llama_layers(model):
        attn = layer.self_attn
        attn._adakv_window_size = int(window_size)
        attn._adakv_budget_ratio = float(budget_ratio)
        attn._adakv_kernel_size = int(kernel_size)
        attn._adakv_pooling = str(pooling)
        attn._adakv_floor_alpha = float(floor_alpha)
        attn._adakv_gqa_func = str(gqa_func)
        attn._adakv_score_query_chunk_size = int(
            score_query_chunk_size
        )
        attn._adakv_skip_layers = int(skip_layers)
        attn._adakv_decode_backend = str(decode_backend)


def _remember_last_queries(
    attn_module: torch.nn.Module,
    query_states: torch.Tensor,
    cache: Optional[Cache],
) -> None:
    """Keep only the final W post-RoPE prompt queries for this layer."""
    window_size = int(
        getattr(attn_module, "_adakv_window_size", 32)
    )
    cache_id = id(cache) if cache is not None else None

    if getattr(
        attn_module,
        "_adakv_query_cache_id",
        None,
    ) != cache_id:
        attn_module._adakv_last_queries = None
        attn_module._adakv_query_cache_id = cache_id

    previous = getattr(
        attn_module,
        "_adakv_last_queries",
        None,
    )
    current = query_states.detach()

    if previous is None:
        merged = current
    else:
        merged = torch.cat([previous, current], dim=2)

    attn_module._adakv_last_queries = (
        merged[:, :, -window_size:, :].contiguous()
    )


@torch.no_grad()
def _compute_official_adakv_scores(
    *,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    window_size: int,
    kernel_size: int,
    pooling: str,
    gqa_func: str,
    query_chunk_size: int,
    scale: float,
) -> torch.Tensor:
    """
    Reproduce official Ada-SnapKV observation-window scores without
    materializing repeated GQA KV heads or the full 4-D attention tensor.

    Returns:
        [1, Hkv, prompt_len-window_size]
    """
    if query_states.shape[0] != 1 or key_states.shape[0] != 1:
        raise NotImplementedError(
            "Ada-SnapKV chunked V1 supports batch size 1."
        )

    _, num_q_heads, actual_window, head_dim = query_states.shape
    _, num_kv_heads, prompt_len, key_dim = key_states.shape

    if head_dim != key_dim:
        raise ValueError("Query/key head dimensions do not match.")
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"Hq={num_q_heads} is not divisible by Hkv={num_kv_heads}."
        )
    if actual_window != window_size:
        raise ValueError(
            f"Expected {window_size} observation queries, "
            f"got {actual_window}."
        )

    history_len = prompt_len - window_size
    if history_len <= 0:
        return torch.empty(
            1,
            num_kv_heads,
            0,
            dtype=query_states.dtype,
            device=query_states.device,
        )

    groups = num_q_heads // num_kv_heads
    q_grouped = query_states.reshape(
        1,
        num_kv_heads,
        groups,
        window_size,
        head_dim,
    )

    scores = torch.empty(
        1,
        num_kv_heads,
        history_len,
        dtype=query_states.dtype,
        device=query_states.device,
    )

    key_positions = torch.arange(
        prompt_len,
        device=query_states.device,
    )
    first_query_position = prompt_len - window_size
    chunk_size = max(1, int(query_chunk_size))

    for kv_head in range(num_kv_heads):
        group_mass = torch.zeros(
            groups,
            history_len,
            dtype=torch.float32,
            device=query_states.device,
        )
        k_head = key_states[0, kv_head]  # [L, D]

        for start in range(0, window_size, chunk_size):
            end = min(start + chunk_size, window_size)
            q_chunk = q_grouped[
                0,
                kv_head,
                :,
                start:end,
                :,
            ]  # [G, C, D]

            # Official code performs QK in model dtype, then computes the
            # softmax in FP32 and casts probabilities back to query dtype.
            logits = torch.einsum(
                "gcd,ld->gcl",
                q_chunk,
                k_head,
            )
            logits.mul_(float(scale))

            absolute_q_positions = torch.arange(
                first_query_position + start,
                first_query_position + end,
                device=query_states.device,
            )
            causal_mask = (
                key_positions.unsqueeze(0)
                > absolute_q_positions.unsqueeze(1)
            )
            logits.masked_fill_(
                causal_mask.unsqueeze(0),
                torch.finfo(logits.dtype).min,
            )

            probs = F.softmax(
                logits,
                dim=-1,
                dtype=torch.float32,
            ).to(dtype=query_states.dtype)

            group_mass.add_(
                probs[:, :, :history_len]
                .float()
                .sum(dim=1)
            )
            del logits, probs

        group_mean = group_mass / float(window_size)
        if gqa_func == "mean":
            kv_score = group_mean.mean(dim=0)
        elif gqa_func == "max":
            kv_score = group_mean.max(dim=0).values
        else:  # validated earlier
            raise ValueError(f"Unsupported gqa_func: {gqa_func}")

        # The official implementation stores attention probabilities in
        # query dtype before pooling.
        scores[0, kv_head].copy_(
            kv_score.to(dtype=query_states.dtype)
        )

    if pooling == "maxpool":
        return F.max_pool1d(
            scores,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
        )
    if pooling == "avgpool":
        return F.avg_pool1d(
            scores,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
        )
    raise ValueError(f"Unsupported pooling: {pooling}")


def _correct_head_capacities(
    capacities_float: torch.Tensor,
    rounded: torch.Tensor,
    *,
    total_budget: int,
    maximum_per_head: int,
) -> torch.Tensor:
    """
    Correct only integer-rounding residuals so the physical budget is exact.
    """
    capacities = rounded.to(dtype=torch.long).clone()
    capacities.clamp_(min=0, max=int(maximum_per_head))

    delta = int(total_budget - int(capacities.sum().item()))
    if delta == 0:
        return capacities

    residual = capacities_float - capacities.float()
    num_heads = int(capacities.numel())

    if delta > 0:
        order = torch.argsort(residual, descending=True).tolist()
        while delta > 0:
            progressed = False
            for head in order:
                if capacities[head] < maximum_per_head:
                    capacities[head] += 1
                    delta -= 1
                    progressed = True
                    if delta == 0:
                        break
            if not progressed:
                raise RuntimeError(
                    "Unable to add the remaining Ada-KV budget."
                )
    else:
        order = torch.argsort(residual, descending=False).tolist()
        while delta < 0:
            progressed = False
            for head in order:
                if capacities[head] > 0:
                    capacities[head] -= 1
                    delta += 1
                    progressed = True
                    if delta == 0:
                        break
            if not progressed:
                raise RuntimeError(
                    "Unable to remove the excess Ada-KV budget."
                )

    if int(capacities.sum().item()) != int(total_budget):
        raise RuntimeError("Ada-KV exact-budget correction failed.")
    return capacities


def _allocate_head_budgets(
    sorted_scores: torch.Tensor,
    *,
    average_history_budget: int,
    floor_alpha: float,
    adaptive: bool,
) -> torch.Tensor:
    """
    Official Ada-KV global Top-k allocation plus safeguard floor.

    sorted_scores: [Hkv, history_len], descending within each head.
    """
    num_heads, history_len = sorted_scores.shape
    average_history_budget = min(
        max(int(average_history_budget), 0),
        int(history_len),
    )
    total_budget = int(num_heads * average_history_budget)

    if total_budget == 0:
        return torch.zeros(
            num_heads,
            dtype=torch.long,
            device=sorted_scores.device,
        )

    if not adaptive or average_history_budget >= history_len:
        return torch.full(
            (num_heads,),
            average_history_budget,
            dtype=torch.long,
            device=sorted_scores.device,
        )

    flat_scores = sorted_scores.reshape(-1)
    global_indices = torch.topk(
        flat_scores,
        k=total_budget,
        dim=-1,
        largest=True,
        sorted=False,
    ).indices
    head_ids = torch.div(
        global_indices,
        history_len,
        rounding_mode="floor",
    )

    raw_counts = torch.zeros(
        num_heads,
        dtype=torch.long,
        device=sorted_scores.device,
    )
    raw_counts.scatter_add_(
        0,
        head_ids,
        torch.ones_like(head_ids),
    )

    floor_capacity = int(
        average_history_budget * float(floor_alpha)
    )
    capacities_float = (
        raw_counts.float() * (1.0 - float(floor_alpha))
        + float(floor_capacity)
    )
    rounded = torch.round(capacities_float)

    return _correct_head_capacities(
        capacities_float,
        rounded,
        total_budget=total_budget,
        maximum_per_head=history_len,
    )


@torch.no_grad()
def finalize_adakv_chunk_prefill(
    model: torch.nn.Module,
    past_key_values: Cache,
    *,
    budget_ratio: float = 0.20,
    window_size: int = 32,
    kernel_size: int = 7,
    pooling: str = "maxpool",
    floor_alpha: float = 0.20,
    gqa_func: str = "mean",
    score_query_chunk_size: int = 8,
    skip_layers: int = 0,
    decode_backend: str = "auto",
) -> Tuple[AdaKVFlattenedCache, Dict[str, Any]]:
    """
    Compress the complete prompt once, after all prompt chunks finish.

    The final average cache length per real KV head is:
        int(prompt_len * budget_ratio)
    including the protected observation window.
    """
    _require_flash_attn()
    _require_dynamic_cache(past_key_values)

    layers = _get_llama_layers(model)
    if not past_key_values.key_cache:
        raise ValueError("Cannot finalize an empty prompt cache.")
    if len(layers) != len(past_key_values.key_cache):
        raise RuntimeError(
            f"Model layers={len(layers)}, cache layers="
            f"{len(past_key_values.key_cache)}"
        )

    prompt_len = int(past_key_values.key_cache[0].shape[-2])
    if prompt_len <= 0:
        raise ValueError("Prompt cache is empty.")

    effective_window = min(int(window_size), prompt_len)
    target_capacity = min(
        prompt_len,
        max(
            effective_window,
            int(prompt_len * float(budget_ratio)),
        ),
    )
    average_history_budget = target_capacity - effective_window
    history_len = prompt_len - effective_window

    new_keys: List[torch.Tensor] = []
    new_values: List[torch.Tensor] = []
    new_meta: List[AdaKVLayerMeta] = []
    all_head_history_budgets: List[List[int]] = []
    all_head_lengths: List[List[int]] = []

    physical_elements_per_layer: List[int] = []
    num_kv_heads_ref: Optional[int] = None

    for layer_idx, layer in enumerate(layers):
        attn = layer.self_attn
        full_k = past_key_values.key_cache[layer_idx]
        full_v = past_key_values.value_cache[layer_idx]

        if full_k.shape[0] != 1:
            raise NotImplementedError(
                "Ada-SnapKV chunked V1 supports batch size 1."
            )
        if int(full_k.shape[-2]) != prompt_len:
            raise RuntimeError(
                "All layers must contain the complete prompt before "
                f"finalization; layer {layer_idx} has "
                f"{full_k.shape[-2]}, expected {prompt_len}."
            )

        num_kv_heads = int(full_k.shape[1])
        num_query_heads = int(attn.num_heads)
        if num_query_heads % num_kv_heads != 0:
            raise RuntimeError(
                f"Layer {layer_idx}: Hq={num_query_heads} is not "
                f"divisible by Hkv={num_kv_heads}."
            )
        query_groups = num_query_heads // num_kv_heads

        if num_kv_heads_ref is None:
            num_kv_heads_ref = num_kv_heads
        elif num_kv_heads != num_kv_heads_ref:
            raise RuntimeError(
                "Ada-KV requires a consistent KV-head count."
            )

        last_queries = getattr(
            attn,
            "_adakv_last_queries",
            None,
        )
        if last_queries is None:
            raise RuntimeError(
                f"Layer {layer_idx} has no saved observation queries. "
                "Call configure_adakv() before chunk prefill."
            )
        if int(last_queries.shape[2]) < effective_window:
            raise RuntimeError(
                f"Layer {layer_idx} saved only "
                f"{last_queries.shape[2]} queries; expected "
                f"{effective_window}."
            )
        last_queries = last_queries[
            :, :, -effective_window:, :
        ]

        if history_len > 0 and average_history_budget > 0:
            scale = float(
                getattr(
                    attn,
                    "scaling",
                    1.0 / math.sqrt(attn.head_dim),
                )
            )
            pooled_scores = _compute_official_adakv_scores(
                query_states=last_queries,
                key_states=full_k,
                window_size=effective_window,
                kernel_size=int(kernel_size),
                pooling=str(pooling),
                gqa_func=str(gqa_func),
                query_chunk_size=int(score_query_chunk_size),
                scale=scale,
            )[0]  # [Hkv, history_len]

            sorted_scores, sorted_indices = torch.sort(
                pooled_scores,
                dim=-1,
                descending=True,
            )
            head_history_budgets = _allocate_head_budgets(
                sorted_scores,
                average_history_budget=average_history_budget,
                floor_alpha=float(floor_alpha),
                adaptive=(layer_idx >= int(skip_layers)),
            )
        else:
            sorted_indices = torch.empty(
                num_kv_heads,
                0,
                dtype=torch.long,
                device=full_k.device,
            )
            head_history_budgets = torch.zeros(
                num_kv_heads,
                dtype=torch.long,
                device=full_k.device,
            )

        layer_k_parts: List[torch.Tensor] = []
        layer_v_parts: List[torch.Tensor] = []
        layer_lengths: List[int] = []

        for head_idx in range(num_kv_heads):
            keep_history = int(
                head_history_budgets[head_idx].item()
            )

            if keep_history > 0:
                history_indices = sorted_indices[
                    head_idx,
                    :keep_history,
                ]
                selected_k = full_k[
                    0,
                    head_idx,
                    :history_len,
                    :,
                ].index_select(0, history_indices)
                selected_v = full_v[
                    0,
                    head_idx,
                    :history_len,
                    :,
                ].index_select(0, history_indices)
            else:
                selected_k = full_k[
                    0,
                    head_idx,
                    :0,
                    :,
                ]
                selected_v = full_v[
                    0,
                    head_idx,
                    :0,
                    :,
                ]

            recent_k = full_k[
                0,
                head_idx,
                prompt_len - effective_window:,
                :,
            ]
            recent_v = full_v[
                0,
                head_idx,
                prompt_len - effective_window:,
                :,
            ]

            selected_k = torch.cat(
                [selected_k, recent_k],
                dim=0,
            ).contiguous()
            selected_v = torch.cat(
                [selected_v, recent_v],
                dim=0,
            ).contiguous()

            layer_k_parts.append(selected_k)
            layer_v_parts.append(selected_v)
            layer_lengths.append(int(selected_k.shape[0]))

        flat_k = torch.cat(layer_k_parts, dim=0).contiguous()
        flat_v = torch.cat(layer_v_parts, dim=0).contiguous()

        meta = AdaKVLayerMeta.from_lengths(
            layer_lengths,
            num_query_groups=query_groups,
            device=full_k.device,
        )

        new_keys.append(flat_k)
        new_values.append(flat_v)
        new_meta.append(meta)
        all_head_history_budgets.append(
            [int(x) for x in head_history_budgets.tolist()]
        )
        all_head_lengths.append(layer_lengths)
        physical_elements_per_layer.append(sum(layer_lengths))

        # Release this layer of the complete prompt cache immediately.
        past_key_values.key_cache[layer_idx] = full_k[:, :, :0, :]
        past_key_values.value_cache[layer_idx] = full_v[:, :, :0, :]
        if hasattr(attn, "_adakv_last_queries"):
            delattr(attn, "_adakv_last_queries")

        del full_k, full_v
        if history_len > 0 and average_history_budget > 0:
            del pooled_scores, sorted_scores, sorted_indices

    assert num_kv_heads_ref is not None
    expected_full_elements = prompt_len * num_kv_heads_ref
    ratios = [
        count / expected_full_elements
        for count in physical_elements_per_layer
    ]
    physical_ratio = float(sum(ratios) / len(ratios))

    cache = AdaKVFlattenedCache(
        key_cache=new_keys,
        value_cache=new_values,
        layer_meta=new_meta,
        prompt_len=prompt_len,
        physical_prompt_ratio=physical_ratio,
        decode_backend=decode_backend,
    )

    flat_budgets = [
        item
        for layer_values in all_head_history_budgets
        for item in layer_values
    ]
    flat_lengths = [
        item
        for layer_values in all_head_lengths
        for item in layer_values
    ]

    stats: Dict[str, Any] = {
        "prompt_len": int(prompt_len),
        "target_capacity_per_head": int(target_capacity),
        "average_history_budget": int(average_history_budget),
        "window_size": int(effective_window),
        "num_kv_heads": int(num_kv_heads_ref),
        "physical_ratio": physical_ratio,
        "decode_backend": cache._adakv_active_backend,
        "history_budget_min": min(flat_budgets),
        "history_budget_max": max(flat_budgets),
        "history_budget_mean": (
            sum(flat_budgets) / len(flat_budgets)
        ),
        "head_length_min": min(flat_lengths),
        "head_length_max": max(flat_lengths),
        "head_length_mean": sum(flat_lengths) / len(flat_lengths),
    }
    return cache, stats


@torch.no_grad()
def adakv_attention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[
        Tuple[torch.Tensor, torch.Tensor]
    ] = None,
    **kwargs: Any,
) -> Tuple[torch.Tensor, None, Optional[Cache]]:
    """
    Llama attention forward for chunk-compatible Ada-SnapKV.
    """
    del attention_mask, output_attentions, use_cache, kwargs
    _require_flash_attn()

    bsz, q_len, _ = hidden_states.size()
    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    query_states = query_states.view(
        bsz,
        q_len,
        self.num_heads,
        self.head_dim,
    ).transpose(1, 2)
    key_states = key_states.view(
        bsz,
        q_len,
        self.num_key_value_heads,
        self.head_dim,
    ).transpose(1, 2)
    value_states = value_states.view(
        bsz,
        q_len,
        self.num_key_value_heads,
        self.head_dim,
    ).transpose(1, 2)

    if position_embeddings is None:
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings

    query_states, key_states = apply_rotary_pos_emb(
        query_states,
        key_states,
        cos,
        sin,
    )

    installed = isinstance(
        past_key_value,
        AdaKVFlattenedCache,
    ) and bool(
        getattr(past_key_value, "_adakv_installed", False)
    )

    if not installed:
        # Chunk prefill: retain complete KV and only roll the final W Qs.
        _remember_last_queries(
            self,
            query_states,
            past_key_value,
        )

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
        if bsz != 1 or q_len != 1:
            raise RuntimeError(
                "Ada-SnapKV flattened decode supports only "
                "batch=1 and q_len=1."
            )

        layer_idx = int(self.layer_idx)
        key_flat, value_flat = past_key_value.update(
            key_states,
            value_states,
            layer_idx,
            None,
        )
        meta = past_key_value.layer_meta[layer_idx]

        num_kv_heads = int(self.num_key_value_heads)
        if self.num_heads % num_kv_heads != 0:
            raise RuntimeError("Invalid Llama GQA head configuration.")
        groups = self.num_heads // num_kv_heads

        # Each real KV head is one varlen sequence. Its associated G query
        # heads are represented as the attention-head dimension.
        query_packed = (
            query_states[0, :, 0, :]
            .reshape(num_kv_heads, groups, self.head_dim)
            .contiguous()
        )
        key_packed = key_flat.unsqueeze(1).contiguous()
        value_packed = value_flat.unsqueeze(1).contiguous()

        attn_output = flash_attn_varlen_func(
            query_packed,
            key_packed,
            value_packed,
            meta.cu_qlen,
            meta.cu_klen,
            1,
            int(meta.max_seqlen_k),
            causal=True,
        )
        # Keep the same internal layout as the prefill branch:
        # [B, Hq, q_len, D]. The common epilogue below transposes it to
        # [B, q_len, Hq, D].
        attn_output = attn_output.reshape(
            1,
            self.num_heads,
            1,
            self.head_dim,
        )

    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, q_len, -1)
    attn_output = self.o_proj(attn_output)
    return attn_output, None, past_key_value


def get_adakv_stats(
    cache: AdaKVFlattenedCache,
) -> Dict[str, Any]:
    if not isinstance(cache, AdaKVFlattenedCache):
        raise TypeError("Expected AdaKVFlattenedCache.")
    return {
        "prompt_len": int(cache._adakv_prompt_len),
        "logical_len": int(cache._adakv_logical_len),
        "physical_prompt_ratio": float(
            cache._adakv_physical_prompt_ratio
        ),
        "decode_backend": str(cache._adakv_active_backend),
    }


__all__ = [
    "AdaKVLayerMeta",
    "AdaKVFlattenedCache",
    "configure_adakv",
    "reset_adakv_state",
    "finalize_adakv_chunk_prefill",
    "adakv_attention_forward",
    "get_adakv_stats",
]
