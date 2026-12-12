from __future__ import annotations

import gc
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import VisualizationConfig
from .oracle import (
    dense_attention_block_mass,
    matched_budget_oracle_blocks,
    selected_mass,
)


PairKey = Tuple[int, int]


def _cpu_float(x: torch.Tensor) -> torch.Tensor:
    return x.detach().to(device="cpu", dtype=torch.float32).contiguous()


def _tuple_int(values: Iterable[int]) -> Tuple[int, ...]:
    return tuple(int(x) for x in values)


def _join_ints(values: Sequence[int]) -> str:
    return ",".join(str(int(x)) for x in values)


class SpectraKVVisualizer:
    def __init__(self) -> None:
        self.config = VisualizationConfig()
        self._pairs: Dict[PairKey, dict] = {}
        self._runtime_meta: Dict[str, object] = {}
        self._current_input_token: Optional[int] = None
        self._finalized = False

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def configure(self, config: VisualizationConfig) -> None:
        self.release_runtime_tensors()
        self.config = config
        self._pairs = {}
        self._runtime_meta = {}
        self._current_input_token = None
        self._finalized = False
        if self.enabled:
            Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
            print(
                "  SpectraKV visualization enabled: "
                f"layers={list(config.layers)}, kv_heads={list(config.kv_heads)}, "
                f"oracle_device={config.oracle_device}, "
                f"max_decode_steps={config.max_decode_steps}",
                flush=True,
            )

    def watches_layer(self, layer_idx: int) -> bool:
        return self.enabled and int(layer_idx) in self.config.layers

    def watches_pair(self, layer_idx: int, kv_head_idx: int) -> bool:
        return (
            self.watches_layer(layer_idx)
            and int(kv_head_idx) in self.config.kv_heads
        )

    def set_decode_input_token(self, token_id: int) -> None:
        self._current_input_token = int(token_id)

    def _pair(self, layer_idx: int, kv_head_idx: int) -> dict:
        key = (int(layer_idx), int(kv_head_idx))
        if key not in self._pairs:
            self._pairs[key] = {
                "layer_idx": key[0],
                "kv_head_idx": key[1],
                "records": [],
            }
        return self._pairs[key]

    @torch.inference_mode()
    def capture_prefill_layer(
        self,
        *,
        layer_idx: int,
        q_blocks: torch.Tensor,
        k_blocks_physical: torch.Tensor,
        full_prompt_k: torch.Tensor,
        num_query_heads: int,
        num_kv_heads: int,
        block_size: int,
    ) -> None:
        if not self.watches_layer(layer_idx):
            return
        if int(num_query_heads) % int(num_kv_heads) != 0:
            raise RuntimeError("Invalid GQA geometry in visualizer")
        group_size = int(num_query_heads) // int(num_kv_heads)
        n_blocks = int(q_blocks.shape[0])
        head_dim = int(q_blocks.shape[-1])

        for kv_head_idx in self.config.kv_heads:
            if kv_head_idx < 0 or kv_head_idx >= int(num_kv_heads):
                raise ValueError(
                    f"KV head {kv_head_idx} outside [0,{int(num_kv_heads)-1}]"
                )
            pair = self._pair(layer_idx, kv_head_idx)
            q_start = int(kv_head_idx) * group_size
            q_end = q_start + group_size
            q_group_mean = q_blocks[:, q_start:q_end, :].mean(dim=1).float()
            k_head_blocks = k_blocks_physical[:, int(kv_head_idx), :].float()
            qk = torch.matmul(q_group_mean, k_head_blocks.transpose(0, 1))
            qk.mul_(1.0 / math.sqrt(head_dim))
            upper = torch.triu(
                torch.ones(
                    (n_blocks, n_blocks),
                    dtype=torch.bool,
                    device=qk.device,
                ),
                diagonal=1,
            )
            qk = qk.masked_fill(upper, float("nan"))

            prompt_k = full_prompt_k[0, int(kv_head_idx)].detach().contiguous()
            if self.config.oracle_device == "gpu":
                prompt_k = prompt_k.clone()
            else:
                prompt_k = prompt_k.to(device="cpu", copy=True)
                try:
                    prompt_k = prompt_k.pin_memory()
                except RuntimeError:
                    pass

            pair.update(
                {
                    "q_head_start": q_start,
                    "q_head_end": q_end,
                    "group_size": group_size,
                    "block_size": int(block_size),
                    "n_blocks": n_blocks,
                    "prompt_len": int(full_prompt_k.shape[2]),
                    "head_dim": head_dim,
                    "qk_block_matrix": _cpu_float(qk),
                    "full_prompt_k": prompt_k,
                }
            )

    def record_static_selection(
        self,
        *,
        layer_idx: int,
        kv_head_idx: int,
        selection,
        n_blocks: int,
    ) -> None:
        if not self.watches_pair(layer_idx, kv_head_idx):
            return
        pair = self._pair(layer_idx, kv_head_idx)
        fields = {
            "sink_blocks": getattr(selection, "sink_blocks", ()),
            "recent_blocks": getattr(selection, "recent_blocks", ()),
            "heavy_blocks": getattr(selection, "heavy_blocks", ()),
            "query_blocks": getattr(selection, "query_blocks", ()),
            "random_blocks": getattr(selection, "random_blocks", ()),
            "static_blocks": getattr(selection, "blocks", ()),
        }
        pair["static"] = {
            name: _tuple_int(values) for name, values in fields.items()
        }
        pair["static"].update(
            {
                "n_blocks": int(n_blocks),
                "target_blocks": int(selection.target_blocks),
                "tau_block_budget": int(selection.tau_block_budget),
                "sink_added": int(selection.sink_added),
                "recent_added": int(selection.recent_added),
                "heavy_added": int(selection.heavy_added),
                "query_added": int(selection.query_added),
                "random_added": int(selection.random_added),
            }
        )

    def record_tau_scores(
        self,
        *,
        layer_idx: int,
        kv_head_idx: int,
        query_block: int,
        q_head_start: int,
        q_head_end: int,
        eligible_lags: torch.Tensor,
        mapped_blocks: torch.Tensor,
        spectral_raw: torch.Tensor,
        spectral_normalized: torch.Tensor,
        observation_raw: torch.Tensor,
        observation_normalized: torch.Tensor,
        combined_scores: torch.Tensor,
        order: torch.Tensor,
        tau_query_gate_lambda: float,
    ) -> None:
        if not self.watches_pair(layer_idx, kv_head_idx):
            return
        pair = self._pair(layer_idx, kv_head_idx)
        pair["tau_scores"] = {
            "query_block": int(query_block),
            "q_head_start": int(q_head_start),
            "q_head_end": int(q_head_end),
            "tau_query_gate_lambda": float(tau_query_gate_lambda),
            "eligible_lags": _cpu_float(eligible_lags),
            "mapped_blocks": _cpu_float(mapped_blocks),
            "spectral_raw": _cpu_float(spectral_raw),
            "spectral_normalized": _cpu_float(spectral_normalized),
            "observation_raw": _cpu_float(observation_raw),
            "observation_normalized": _cpu_float(observation_normalized),
            "combined_scores": _cpu_float(combined_scores),
            "order": order.detach().cpu().long().contiguous(),
        }

    def record_tau_install(
        self,
        *,
        layer_idx: int,
        kv_head_idx: int,
        ranked_tau_lags: Sequence[int],
        positive_lag_count: int,
        initial_tau_blocks: Sequence[int],
        tau_block_budget: int,
        prefill_query_block: int,
        full_prompt_blocks: int,
        tau_window: int,
    ) -> None:
        if not self.watches_pair(layer_idx, kv_head_idx):
            return
        pair = self._pair(layer_idx, kv_head_idx)
        pair["tau_install"] = {
            "ranked_tau_lags": _tuple_int(ranked_tau_lags),
            "positive_lag_count": int(positive_lag_count),
            "initial_tau_blocks": _tuple_int(initial_tau_blocks),
            "tau_block_budget": int(tau_block_budget),
            "prefill_query_block": int(prefill_query_block),
            "full_prompt_blocks": int(full_prompt_blocks),
            "tau_window": int(tau_window),
        }

    def record_runtime_metadata(self, **kwargs) -> None:
        if self.enabled:
            self._runtime_meta.update(kwargs)

    @torch.inference_mode()
    def record_decode_layer(
        self,
        *,
        layer_idx: int,
        query_states: torch.Tensor,
        state,
        logical_position: int,
    ) -> None:
        if not self.watches_layer(layer_idx):
            return
        decode_step = int(logical_position) - int(state.prompt_len)
        if decode_step < 0 or decode_step >= int(self.config.max_decode_steps):
            return

        layer_state = state.layers.get(int(layer_idx))
        if layer_state is None:
            return
        query_block = int(state.current_query_block)

        for kv_head_idx in self.config.kv_heads:
            if kv_head_idx not in layer_state.kv_heads:
                continue
            pair = self._pair(layer_idx, kv_head_idx)
            if "full_prompt_k" not in pair:
                continue
            records = pair["records"]
            if records and int(records[-1]["decode_step"]) == decode_step:
                continue

            head_state = layer_state.kv_heads[int(kv_head_idx)]
            q_group = query_states[
                0,
                int(head_state.q_head_start):int(head_state.q_head_end),
                0,
                :,
            ].detach()
            block_mass = dense_attention_block_mass(
                q_group,
                pair["full_prompt_k"],
                block_size=int(state.block_size),
            )
            oracle_blocks = matched_budget_oracle_blocks(
                block_mass,
                tau_budget=int(head_state.tau_block_budget),
                static_blocks=head_state.static_blocks,
                full_prompt_blocks=int(state.full_prompt_blocks),
            )
            tau_blocks = _tuple_int(head_state.current_tau_blocks)
            active_lags = tuple(query_block - int(b) for b in tau_blocks)
            tau_set = set(tau_blocks)
            oracle_set = set(oracle_blocks)
            matched = tuple(sorted(tau_set & oracle_set))
            missed = tuple(sorted(oracle_set - tau_set))
            extra = tuple(sorted(tau_set - oracle_set))
            recall = len(matched) / max(len(oracle_set), 1)
            union = tau_set | oracle_set
            jaccard = len(matched) / max(len(union), 1)
            skv_mass = selected_mass(block_mass, tau_blocks)
            oracle_mass = selected_mass(block_mass, oracle_blocks)
            relative_mass = skv_mass / max(oracle_mass, 1e-12)

            previous = records[-1]["tau_blocks"] if records else ()
            previous_set = set(previous)
            evicted = tuple(sorted(previous_set - tau_set))
            loaded = tuple(sorted(tau_set - previous_set))

            records.append(
                {
                    "decode_step": decode_step,
                    "input_token_id": self._current_input_token,
                    "logical_position": int(logical_position),
                    "query_block": query_block,
                    "tau_blocks": tau_blocks,
                    "active_lags": active_lags,
                    "oracle_blocks": oracle_blocks,
                    "matched_blocks": matched,
                    "missed_blocks": missed,
                    "extra_blocks": extra,
                    "evicted_blocks": evicted,
                    "loaded_blocks": loaded,
                    "recall_at_k": float(recall),
                    "jaccard": float(jaccard),
                    "skv_tau_mass": float(skv_mass),
                    "oracle_tau_mass": float(oracle_mass),
                    "relative_mass": float(relative_mass),
                    "oracle_block_mass": block_mass.numpy(),
                }
            )

    def _metadata_for_pair(self, pair: dict) -> dict:
        static = pair.get("static", {})
        install = pair.get("tau_install", {})
        return {
            "build_id": "SKV_VIS_HOOKS_DENSE_ORACLE_V1_20260731",
            "config": asdict(self.config),
            "runtime": self._runtime_meta,
            "layer_idx": int(pair["layer_idx"]),
            "kv_head_idx": int(pair["kv_head_idx"]),
            "q_head_start": int(pair.get("q_head_start", -1)),
            "q_head_end": int(pair.get("q_head_end", -1)),
            "prompt_len": int(pair.get("prompt_len", 0)),
            "block_size": int(pair.get("block_size", 0)),
            "n_blocks": int(pair.get("n_blocks", 0)),
            "static": {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in static.items()
            },
            "tau_install": {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in install.items()
            },
            "num_decode_records": len(pair.get("records", [])),
        }

    def finalize(self) -> List[Path]:
        if not self.enabled or self._finalized:
            return []
        self._finalized = True
        from .plotter import save_pair_outputs

        root = Path(self.config.output_dir) / self.config.sample_name
        root.mkdir(parents=True, exist_ok=True)
        outputs: List[Path] = []
        for key in sorted(self._pairs):
            pair = self._pairs[key]
            if "qk_block_matrix" not in pair:
                print(f"  [SKV-VIS] skip L{key[0]} H{key[1]}: no prefill QK")
                continue
            pair_dir = root / f"layer{key[0]:02d}_kvhead{key[1]:02d}"
            pair_dir.mkdir(parents=True, exist_ok=True)
            metadata = self._metadata_for_pair(pair)
            created = save_pair_outputs(
                pair=pair,
                metadata=metadata,
                output_dir=pair_dir,
                qk_percentile=float(self.config.qk_percentile),
            )
            outputs.extend(created)
        print(f"  [SKV-VIS] outputs: {root}", flush=True)
        self.release_runtime_tensors()
        return outputs

    def release_runtime_tensors(self) -> None:
        for pair in self._pairs.values():
            pair.pop("full_prompt_k", None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_GLOBAL_VISUALIZER = SpectraKVVisualizer()


def get_skv_visualizer() -> SpectraKVVisualizer:
    return _GLOBAL_VISUALIZER


def configure_skv_visualization(
    *,
    enabled: bool,
    layers: Iterable[int],
    kv_heads: Iterable[int],
    output_dir: str,
    sample_name: str,
    max_decode_steps: int = 512,
    qk_percentile: float = 99.0,
    oracle_device: str = "gpu",
) -> SpectraKVVisualizer:
    config = VisualizationConfig.build(
        enabled=enabled,
        layers=layers,
        kv_heads=kv_heads,
        output_dir=output_dir,
        sample_name=sample_name,
        max_decode_steps=max_decode_steps,
        qk_percentile=qk_percentile,
        oracle_device=oracle_device,
    )
    _GLOBAL_VISUALIZER.configure(config)
    return _GLOBAL_VISUALIZER


def finalize_skv_visualization() -> List[Path]:
    return _GLOBAL_VISUALIZER.finalize()
