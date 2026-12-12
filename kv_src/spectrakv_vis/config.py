from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple


def _normalize_ints(values: Iterable[int]) -> Tuple[int, ...]:
    return tuple(sorted({int(v) for v in values}))


@dataclass(frozen=True)
class VisualizationConfig:
    enabled: bool = False
    layers: Tuple[int, ...] = ()
    kv_heads: Tuple[int, ...] = ()
    output_dir: str = "/tmp/spectrakv_vis"
    sample_name: str = "sample"
    max_decode_steps: int = 512
    qk_percentile: float = 99.0
    oracle_device: str = "gpu"

    @classmethod
    def build(
        cls,
        *,
        enabled: bool,
        layers: Iterable[int],
        kv_heads: Iterable[int],
        output_dir: str,
        sample_name: str,
        max_decode_steps: int,
        qk_percentile: float,
        oracle_device: str,
    ) -> "VisualizationConfig":
        layers_t = _normalize_ints(layers)
        heads_t = _normalize_ints(kv_heads)
        if enabled and not layers_t:
            raise ValueError("At least one visualization layer is required")
        if enabled and not heads_t:
            raise ValueError("At least one visualization KV head is required")
        if max_decode_steps <= 0:
            raise ValueError("max_decode_steps must be positive")
        if not 50.0 <= float(qk_percentile) <= 100.0:
            raise ValueError("qk_percentile must be in [50, 100]")
        oracle_device = str(oracle_device).lower()
        if oracle_device not in {"gpu", "cpu"}:
            raise ValueError("oracle_device must be gpu or cpu")
        return cls(
            enabled=bool(enabled),
            layers=layers_t,
            kv_heads=heads_t,
            output_dir=str(Path(output_dir)),
            sample_name=str(sample_name),
            max_decode_steps=int(max_decode_steps),
            qk_percentile=float(qk_percentile),
            oracle_device=oracle_device,
        )
