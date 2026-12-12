from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


def _mask_from_blocks(rows: Sequence[Sequence[int]], n_blocks: int) -> np.ndarray:
    mask = np.zeros((len(rows), int(n_blocks)), dtype=np.uint8)
    for row_idx, blocks in enumerate(rows):
        valid = [int(x) for x in blocks if 0 <= int(x) < int(n_blocks)]
        if valid:
            mask[row_idx, valid] = 1
    return mask


def _static_matrix(static: dict, n_blocks: int) -> np.ndarray:
    names = [
        "sink_blocks",
        "recent_blocks",
        "heavy_blocks",
        "query_blocks",
        "random_blocks",
        "static_blocks",
    ]
    return _mask_from_blocks([static.get(name, ()) for name in names], n_blocks)


def _difference_raster(records: list, n_blocks: int) -> np.ndarray:
    result = np.zeros((len(records), n_blocks), dtype=np.uint8)
    for row, record in enumerate(records):
        matched = set(record["matched_blocks"])
        missed = set(record["missed_blocks"])
        extra = set(record["extra_blocks"])
        for block in matched:
            if 0 <= block < n_blocks:
                result[row, block] = 1
        for block in missed:
            if 0 <= block < n_blocks:
                result[row, block] = 2
        for block in extra:
            if 0 <= block < n_blocks:
                result[row, block] = 3
    return result


def _finite_clip(matrix: np.ndarray, percentile: float) -> float:
    values = np.abs(matrix[np.isfinite(matrix)])
    if values.size == 0:
        return 1.0
    clip = float(np.percentile(values, percentile))
    return max(clip, 1e-6)


def save_pair_outputs(
    *,
    pair: dict,
    metadata: dict,
    output_dir: Path,
    qk_percentile: float,
) -> List[Path]:
    output_dir = Path(output_dir)
    records = pair.get("records", [])
    n_blocks = int(pair.get("n_blocks", 0))
    qk = pair["qk_block_matrix"].numpy()
    static = pair.get("static", {})
    tau_scores = pair.get("tau_scores", {})

    tau_block_raster = _mask_from_blocks(
        [r["tau_blocks"] for r in records], n_blocks
    )
    tau_lag_raster = _mask_from_blocks(
        [r["active_lags"] for r in records], n_blocks
    )
    oracle_raster = _mask_from_blocks(
        [r["oracle_blocks"] for r in records], n_blocks
    )
    difference_raster = _difference_raster(records, n_blocks)
    static_matrix = _static_matrix(static, n_blocks)
    oracle_mass = (
        np.stack([r["oracle_block_mass"] for r in records], axis=0)
        if records
        else np.zeros((0, n_blocks), dtype=np.float32)
    )

    npz_path = output_dir / "tensors.npz"
    np.savez_compressed(
        npz_path,
        qk_block_matrix=qk,
        static_matrix=static_matrix,
        tau_block_raster=tau_block_raster,
        tau_lag_raster=tau_lag_raster,
        oracle_tau_raster=oracle_raster,
        difference_raster=difference_raster,
        oracle_block_mass=oracle_mass,
        eligible_lags=np.asarray(
            tau_scores.get("eligible_lags", np.zeros(0)), dtype=np.float32
        ),
        mapped_blocks=np.asarray(
            tau_scores.get("mapped_blocks", np.zeros(0)), dtype=np.float32
        ),
        spectral_raw=np.asarray(
            tau_scores.get("spectral_raw", np.zeros(0)), dtype=np.float32
        ),
        spectral_normalized=np.asarray(
            tau_scores.get("spectral_normalized", np.zeros(0)), dtype=np.float32
        ),
        observation_raw=np.asarray(
            tau_scores.get("observation_raw", np.zeros(0)), dtype=np.float32
        ),
        observation_normalized=np.asarray(
            tau_scores.get("observation_normalized", np.zeros(0)), dtype=np.float32
        ),
        combined_scores=np.asarray(
            tau_scores.get("combined_scores", np.zeros(0)), dtype=np.float32
        ),
    )

    json_path = output_dir / "metadata.json"
    json_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    tsv_path = output_dir / "decode_records.tsv"
    fieldnames = [
        "decode_step",
        "input_token_id",
        "logical_position",
        "query_block",
        "tau_blocks",
        "active_lags",
        "oracle_blocks",
        "matched_blocks",
        "missed_blocks",
        "extra_blocks",
        "evicted_blocks",
        "loaded_blocks",
        "recall_at_k",
        "jaccard",
        "skv_tau_mass",
        "oracle_tau_mass",
        "relative_mass",
    ]
    with tsv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in fieldnames}
            for key in (
                "tau_blocks",
                "active_lags",
                "oracle_blocks",
                "matched_blocks",
                "missed_blocks",
                "extra_blocks",
                "evicted_blocks",
                "loaded_blocks",
            ):
                row[key] = ",".join(str(int(x)) for x in row[key])
            writer.writerow(row)

    fig_path = output_dir / "overview.png"
    fig = plt.figure(figsize=(18, 31), constrained_layout=True)
    gs = fig.add_gridspec(8, 1, height_ratios=[5.5, 1.2, 2.0, 1.5, 1.5, 1.5, 1.5, 1.8])

    ax = fig.add_subplot(gs[0])
    clip = _finite_clip(qk, qk_percentile)
    im = ax.imshow(qk, origin="upper", aspect="auto", cmap="coolwarm", vmin=-clip, vmax=clip)
    ax.set_title(
        f"Layer {pair['layer_idx']} / KV head {pair['kv_head_idx']} — block QK (GQA group mean, lower triangle)"
    )
    ax.set_xlabel("Key block")
    ax.set_ylabel("Query block")
    fig.colorbar(im, ax=ax, fraction=0.018, pad=0.01, label="QK / sqrt(d)")

    ax = fig.add_subplot(gs[1])
    ax.imshow(static_matrix, aspect="auto", interpolation="nearest", cmap=ListedColormap(["white", "black"]), vmin=0, vmax=1)
    ax.set_yticks(range(6), ["Sink", "Recent", "Heavy", "Query", "Random fill", "Static union"])
    ax.set_xlabel("Prompt block")
    ax.set_title("Static block composition")

    ax = fig.add_subplot(gs[2])
    lags = np.asarray(tau_scores.get("eligible_lags", np.zeros(0)))
    if lags.size:
        ax.plot(lags, np.asarray(tau_scores["spectral_normalized"]), label="Spectral S-hat", linewidth=1.0)
        ax.plot(lags, np.asarray(tau_scores["observation_normalized"]), label="Query O-hat", linewidth=1.0)
        ax.plot(lags, np.asarray(tau_scores["combined_scores"]), label="Final F", linewidth=1.2)
        install = pair.get("tau_install", {})
        for lag in list(install.get("ranked_tau_lags", ()))[: max(1, int(install.get("tau_block_budget", 0)) )]:
            ax.axvline(int(lag), alpha=0.08, linewidth=0.7)
    ax.set_xlabel("Relative lag τ")
    ax.set_ylabel("Normalized score")
    ax.set_title("Query-gated Tau ranking")
    ax.legend(loc="upper right", ncol=3)

    decode_steps = [r["decode_step"] for r in records]
    extent = [0, n_blocks, (decode_steps[-1] + 1 if decode_steps else 1), 0]

    ax = fig.add_subplot(gs[3])
    ax.imshow(tau_lag_raster, aspect="auto", interpolation="nearest", cmap=ListedColormap(["white", "black"]), extent=extent)
    ax.set_title("Active relative-lag raster (every generated token)")
    ax.set_xlabel("Effective lag")
    ax.set_ylabel("Decode step")

    ax = fig.add_subplot(gs[4])
    ax.imshow(tau_block_raster, aspect="auto", interpolation="nearest", cmap=ListedColormap(["white", "black"]), extent=extent)
    ax.set_title("SpectraKV Tau absolute-block raster")
    ax.set_xlabel("Prompt block")
    ax.set_ylabel("Decode step")

    ax = fig.add_subplot(gs[5])
    ax.imshow(oracle_raster, aspect="auto", interpolation="nearest", cmap=ListedColormap(["white", "black"]), extent=extent)
    ax.set_title("Matched-budget dense-attention Oracle Tau blocks")
    ax.set_xlabel("Prompt block")
    ax.set_ylabel("Decode step")

    ax = fig.add_subplot(gs[6])
    diff_cmap = ListedColormap(["white", "#2ca02c", "#d62728", "#1f77b4"])
    ax.imshow(difference_raster, aspect="auto", interpolation="nearest", cmap=diff_cmap, vmin=0, vmax=3, extent=extent)
    ax.set_title("Tau comparison: green=match, red=Oracle missed, blue=SKV extra")
    ax.set_xlabel("Prompt block")
    ax.set_ylabel("Decode step")

    ax = fig.add_subplot(gs[7])
    if records:
        x = np.asarray(decode_steps)
        ax.plot(x, [r["recall_at_k"] for r in records], label="Recall@K")
        ax.plot(x, [r["jaccard"] for r in records], label="Jaccard")
        ax.plot(x, [r["relative_mass"] for r in records], label="Relative attention mass")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Decode step")
    ax.set_ylabel("Score")
    ax.set_title("Tau-vs-Oracle metrics")
    ax.legend(loc="lower right", ncol=3)

    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    return [fig_path, npz_path, tsv_path, json_path]
