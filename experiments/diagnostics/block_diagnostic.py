# BUILD_ID: SKV_BLOCK_DIAGNOSTIC_V1_20260722
"""
Locate the ground-truth value in the final tokenized KV-retrieval prompt and
compare its physical prompt block(s) with every layer/KV-head cache selection.

This module does not change inference. Call diagnose_kv_retrieval_blocks()
immediately after install_dynamic_tau_eviction().
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch


_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{12}\b"
)


def _as_string_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        result: List[str] = []
        for item in value:
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, (list, tuple)):
                result.extend(_as_string_list(item))
        return result
    return [str(value)]


def _answer_candidates(json_obj: Dict[str, Any]) -> List[str]:
    candidates: List[str] = []
    for field in ("answers", "answer", "output", "reference", "target"):
        candidates.extend(_as_string_list(json_obj.get(field)))

    # Keep UUID-like answers first and remove duplicates.
    uuid_values: List[str] = []
    other_values: List[str] = []
    seen: Set[str] = set()

    for value in candidates:
        value = value.strip()
        if not value or value in seen:
            continue
        seen.add(value)
        if _UUID_RE.fullmatch(value):
            uuid_values.append(value)
        else:
            other_values.append(value)

    return uuid_values + other_values


def _find_all_subsequences(
    sequence: Sequence[int],
    pattern: Sequence[int],
) -> List[Tuple[int, int]]:
    if not pattern or len(pattern) > len(sequence):
        return []

    first = int(pattern[0])
    width = len(pattern)
    matches: List[Tuple[int, int]] = []

    for start, token_id in enumerate(sequence):
        if int(token_id) != first:
            continue
        end = start + width
        if end > len(sequence):
            break
        if all(
            int(sequence[start + offset]) == int(pattern[offset])
            for offset in range(width)
        ):
            matches.append((start, end))

    return matches


def _find_text_token_spans(
    tokenizer,
    input_ids: Sequence[int],
    text: str,
) -> List[Tuple[int, int]]:
    """
    Try tokenizations that differ only in the immediate textual boundary.
    UUIDs often begin after a quote or a space, so one form alone is unsafe.
    """
    variants = (
        text,
        " " + text,
        '"' + text + '"',
        ' "' + text + '"',
        ": " + text,
        ': "' + text + '"',
    )

    spans: Set[Tuple[int, int]] = set()
    for variant in variants:
        pattern = tokenizer(
            variant,
            add_special_tokens=False,
            return_attention_mask=False,
        ).input_ids
        for start, end in _find_all_subsequences(input_ids, pattern):
            spans.add((int(start), int(end)))

    return sorted(spans)


def _blocks_for_spans(
    spans: Iterable[Tuple[int, int]],
    block_size: int,
) -> List[int]:
    blocks: Set[int] = set()
    for start, end in spans:
        if end <= start:
            continue
        first_block = int(start) // int(block_size)
        last_block = (int(end) - 1) // int(block_size)
        blocks.update(range(first_block, last_block + 1))
    return sorted(blocks)


def _extract_query_key(
    tokenizer,
    input_ids: Sequence[int],
    json_obj: Dict[str, Any],
) -> Optional[str]:
    # Prefer the final rendered prompt because it is exactly what the model saw.
    tail_ids = list(input_ids[-4096:])
    tail_text = tokenizer.decode(
        tail_ids,
        skip_special_tokens=True,
    )

    key_patterns = (
        r'Key\s*:\s*"([^"]+)"',
        r"specified key\s*[:=]\s*['\"]?([0-9a-fA-F-]{36})",
        r"key\s*[:=]\s*['\"]?([0-9a-fA-F-]{36})",
    )
    for pattern in key_patterns:
        matches = re.findall(
            pattern,
            tail_text,
            flags=re.IGNORECASE,
        )
        if matches:
            return str(matches[-1]).strip()

    # Fallback to raw dataset fields.
    raw_parts = [
        str(json_obj.get(field, ""))
        for field in ("input", "context", "question", "prompt")
    ]
    raw_text = "\n".join(raw_parts)
    matches = _UUID_RE.findall(raw_text)
    if matches:
        return matches[-1]

    return None


def _timeline_for_head(
    head_state,
    initial_query_block: int,
    last_query_block: int,
) -> Dict[int, Tuple[int, ...]]:
    current = tuple(
        int(x)
        for x in head_state.current_tau_blocks
    )
    timeline = {
        int(initial_query_block): current,
    }

    for query_block in range(
        int(initial_query_block) + 1,
        int(last_query_block) + 1,
    ):
        transition = head_state.transition_plan.get(query_block)
        if transition is not None:
            current = tuple(
                int(x)
                for x in transition.target_blocks
            )
        timeline[int(query_block)] = current

    return timeline


def _best_lag_rank_for_truth(
    ranked_tau_lags: Sequence[int],
    query_block: int,
    truth_blocks: Sequence[int],
    tau_window: int,
) -> Optional[int]:
    """
    Return the best 1-based lag rank capable of selecting a truth block.

    A truth block b can be produced by a lag center at b+d, where
    d is within [-tau_window, tau_window].
    """
    rank_map = {
        int(lag): rank
        for rank, lag in enumerate(ranked_tau_lags, start=1)
    }

    ranks: List[int] = []
    for block_id in truth_blocks:
        for offset in range(-int(tau_window), int(tau_window) + 1):
            center = int(block_id) - int(offset)
            lag = int(query_block) - center
            rank = rank_map.get(lag)
            if rank is not None:
                ranks.append(int(rank))

    return min(ranks) if ranks else None


@torch.no_grad()
def diagnose_kv_retrieval_blocks(
    *,
    tokenizer,
    input_ids: torch.Tensor,
    json_obj: Dict[str, Any],
    past_key_values,
    sample_idx: int,
    output_dir: str = "/tmp/skv_block_diag",
) -> Dict[str, Any]:
    """
    Diagnose ground-truth block coverage for the installed GQA Tau cache.

    Call this immediately after install_dynamic_tau_eviction() and before
    decode starts.
    """
    if not getattr(
        past_key_values,
        "_skv_dynamic_tau",
        False,
    ):
        raise RuntimeError(
            "Dynamic Tau is not installed on past_key_values"
        )

    state = past_key_values._skv_dynamic_tau_state
    block_size = int(state.block_size)
    ids = [
        int(x)
        for x in input_ids.detach().cpu().tolist()
    ]

    answers = _answer_candidates(json_obj)
    answer_matches: List[Dict[str, Any]] = []
    truth_blocks: Set[int] = set()

    for answer in answers:
        spans = _find_text_token_spans(
            tokenizer,
            ids,
            answer,
        )
        blocks = _blocks_for_spans(
            spans,
            block_size,
        )
        if spans:
            answer_matches.append(
                {
                    "answer": answer,
                    "token_spans": [
                        [int(start), int(end)]
                        for start, end in spans
                    ],
                    "blocks": blocks,
                }
            )
            truth_blocks.update(blocks)

    if not truth_blocks:
        decoded = tokenizer.decode(
            ids,
            skip_special_tokens=True,
        )
        present = [
            answer
            for answer in answers
            if answer and answer in decoded
        ]
        raise RuntimeError(
            "Ground-truth answer tokens were not located in the final prompt. "
            f"answers={answers}, text_present={present}. "
            "This usually means the answer was truncated or the dataset field "
            "name differs."
        )

    truth_blocks_sorted = sorted(truth_blocks)

    query_key = _extract_query_key(
        tokenizer,
        ids,
        json_obj,
    )
    query_key_spans: List[Tuple[int, int]] = []
    query_key_blocks: List[int] = []
    if query_key:
        query_key_spans = _find_text_token_spans(
            tokenizer,
            ids,
            query_key,
        )
        query_key_blocks = _blocks_for_spans(
            query_key_spans,
            block_size,
        )

    static_blocks = set(
        int(x)
        for x in state.static_selection.blocks
    )
    static_truth_hits = sorted(
        static_blocks.intersection(truth_blocks)
    )

    query_blocks = list(
        range(
            int(state.current_query_block),
            int(state.last_query_block) + 1,
        )
    )

    rows: List[Dict[str, Any]] = []
    summaries: Dict[str, Any] = {}

    for query_block in query_blocks:
        any_hit_pairs = 0
        all_hit_pairs = 0
        per_layer_hit_heads: Dict[int, int] = {}
        per_truth_block_coverage = {
            int(block_id): 0
            for block_id in truth_blocks_sorted
        }

        for layer_idx, layer_state in sorted(state.layers.items()):
            layer_hits = 0

            for kv_head_idx, head_state in sorted(
                layer_state.kv_heads.items()
            ):
                timeline = _timeline_for_head(
                    head_state,
                    int(state.current_query_block),
                    int(state.last_query_block),
                )
                tau_blocks = set(
                    timeline[int(query_block)]
                )
                selected_blocks = static_blocks.union(tau_blocks)
                hit_blocks = sorted(
                    truth_blocks.intersection(selected_blocks)
                )
                missing_blocks = sorted(
                    truth_blocks.difference(selected_blocks)
                )

                any_hit = bool(hit_blocks)
                all_hit = not missing_blocks

                if any_hit:
                    any_hit_pairs += 1
                    layer_hits += 1
                if all_hit:
                    all_hit_pairs += 1

                for block_id in hit_blocks:
                    per_truth_block_coverage[int(block_id)] += 1

                best_rank = _best_lag_rank_for_truth(
                    head_state.ranked_tau_lags,
                    int(query_block),
                    truth_blocks_sorted,
                    int(state.tau_window),
                )

                rows.append(
                    {
                        "sample_idx": int(sample_idx),
                        "query_block": int(query_block),
                        "layer": int(layer_idx),
                        "kv_head": int(kv_head_idx),
                        "q_head_start": int(head_state.q_head_start),
                        "q_head_end_exclusive": int(head_state.q_head_end),
                        "truth_blocks": " ".join(
                            map(str, truth_blocks_sorted)
                        ),
                        "static_truth_hits": " ".join(
                            map(str, static_truth_hits)
                        ),
                        "tau_truth_hits": " ".join(
                            map(
                                str,
                                sorted(
                                    truth_blocks.intersection(tau_blocks)
                                ),
                            )
                        ),
                        "selected_truth_hits": " ".join(
                            map(str, hit_blocks)
                        ),
                        "missing_truth_blocks": " ".join(
                            map(str, missing_blocks)
                        ),
                        "any_truth_hit": int(any_hit),
                        "all_truth_hit": int(all_hit),
                        "best_truth_lag_rank": (
                            "" if best_rank is None else int(best_rank)
                        ),
                        "tau_block_count": len(tau_blocks),
                        "selected_block_count": len(selected_blocks),
                        "tau_blocks": " ".join(
                            map(str, sorted(tau_blocks))
                        ),
                    }
                )

            per_layer_hit_heads[int(layer_idx)] = int(layer_hits)

        summaries[str(query_block)] = {
            "any_hit_pairs": int(any_hit_pairs),
            "all_hit_pairs": int(all_hit_pairs),
            "total_pairs": int(state.num_layers * state.num_kv_heads),
            "per_layer_hit_kv_heads": per_layer_hit_heads,
            "per_truth_block_pair_coverage": per_truth_block_coverage,
        }

    result: Dict[str, Any] = {
        "sample_idx": int(sample_idx),
        "prompt_tokens": len(ids),
        "block_size": block_size,
        "n_prompt_blocks": int(state.n_prompt_blocks),
        "full_prompt_blocks": int(state.full_prompt_blocks),
        "initial_query_block": int(state.current_query_block),
        "last_query_block": int(state.last_query_block),
        "answers_considered": answers,
        "answer_matches": answer_matches,
        "truth_blocks": truth_blocks_sorted,
        "query_key": query_key,
        "query_key_token_spans": [
            [int(start), int(end)]
            for start, end in query_key_spans
        ],
        "query_key_blocks": query_key_blocks,
        "static_blocks": sorted(static_blocks),
        "static_truth_hits": static_truth_hits,
        "summaries": summaries,
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    stem = f"sample_{int(sample_idx):04d}"

    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}_pairs.csv"

    json_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if rows:
        with csv_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(rows)

    print(
        "\n  [BLOCK-DIAG] "
        f"sample={sample_idx}, "
        f"answer_blocks={truth_blocks_sorted}, "
        f"query_key_blocks={query_key_blocks}, "
        f"static_hits={static_truth_hits}"
    )
    for query_block in query_blocks:
        summary = summaries[str(query_block)]
        print(
            "  [BLOCK-DIAG] "
            f"q_block={query_block}: "
            f"any_hit={summary['any_hit_pairs']}/"
            f"{summary['total_pairs']}, "
            f"all_hit={summary['all_hit_pairs']}/"
            f"{summary['total_pairs']}, "
            f"truth_coverage="
            f"{summary['per_truth_block_pair_coverage']}"
        )
        print(
            "  [BLOCK-DIAG] "
            f"per_layer_hit_heads="
            f"{summary['per_layer_hit_kv_heads']}"
        )

    print(
        "  [BLOCK-DIAG] "
        f"JSON={json_path}"
    )
    print(
        "  [BLOCK-DIAG] "
        f"CSV={csv_path}\n"
    )

    return result


__all__ = [
    "diagnose_kv_retrieval_blocks",
]
