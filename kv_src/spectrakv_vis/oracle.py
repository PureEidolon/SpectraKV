from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple

import torch


def _block_sum(token_mass: torch.Tensor, block_size: int) -> torch.Tensor:
    length = int(token_mass.numel())
    n_blocks = (length + int(block_size) - 1) // int(block_size)
    pad = n_blocks * int(block_size) - length
    if pad > 0:
        token_mass = torch.nn.functional.pad(token_mass, (0, pad))
    return token_mass.view(n_blocks, int(block_size)).sum(dim=1)


@torch.inference_mode()
def dense_attention_block_mass(
    query_group: torch.Tensor,
    full_prompt_k: torch.Tensor,
    *,
    block_size: int,
) -> torch.Tensor:
    """Exact prompt-only dense-attention mass for one GQA group.

    query_group: [G, D], post-RoPE decode queries.
    full_prompt_k: [L, D], post-RoPE prompt keys for one physical KV head.
    Returns CPU float32 [ceil(L / block_size)].
    """
    if query_group.ndim != 2 or full_prompt_k.ndim != 2:
        raise ValueError(
            f"Expected query_group=[G,D], full_prompt_k=[L,D], got "
            f"{tuple(query_group.shape)} and {tuple(full_prompt_k.shape)}"
        )
    if int(query_group.shape[-1]) != int(full_prompt_k.shape[-1]):
        raise ValueError("Query/key head dimensions differ")

    device = query_group.device
    if full_prompt_k.device != device:
        full_prompt_k = full_prompt_k.to(device=device, non_blocking=True)

    scale = 1.0 / math.sqrt(int(query_group.shape[-1]))
    logits = torch.matmul(
        query_group.to(dtype=torch.float32),
        full_prompt_k.to(dtype=torch.float32).transpose(0, 1),
    )
    logits.mul_(scale)
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    token_mass = probs.mean(dim=0)
    block_mass = _block_sum(token_mass, int(block_size))
    return block_mass.detach().cpu()


def matched_budget_oracle_blocks(
    block_mass: torch.Tensor,
    *,
    tau_budget: int,
    static_blocks: Iterable[int],
    full_prompt_blocks: int,
) -> Tuple[int, ...]:
    """Top-K non-static full prompt blocks under the Tau budget."""
    tau_budget = int(tau_budget)
    full_prompt_blocks = int(full_prompt_blocks)
    if tau_budget <= 0 or full_prompt_blocks <= 0:
        return ()

    scores = block_mass[:full_prompt_blocks].clone().float()
    static = {int(x) for x in static_blocks}
    if static:
        valid_static = [x for x in static if 0 <= x < full_prompt_blocks]
        if valid_static:
            scores[torch.tensor(valid_static, dtype=torch.long)] = float("-inf")

    finite_count = int(torch.isfinite(scores).sum().item())
    k = min(tau_budget, finite_count)
    if k <= 0:
        return ()
    indices = torch.topk(scores, k=k, largest=True, sorted=True).indices
    return tuple(int(x) for x in indices.tolist())


def selected_mass(block_mass: torch.Tensor, blocks: Sequence[int]) -> float:
    valid = [int(x) for x in blocks if 0 <= int(x) < int(block_mass.numel())]
    if not valid:
        return 0.0
    idx = torch.tensor(valid, dtype=torch.long)
    return float(block_mass.index_select(0, idx).sum().item())
