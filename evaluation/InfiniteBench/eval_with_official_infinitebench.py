# evaluation/eval_with_official_infinitebench.py
#
# 使用 InfiniteBench 官方 compute_scores.py 评分逻辑，
# 同时保留 prefill/decode/ms_per_token/kv_ratio 等效率指标。
#
# 说明：
# 1. 评分函数无法解析的预测按 0 分计入，不再从分母中删除。
# 2. n 表示结果文件中的有效 JSON 样本总数。
# 3. speedup = FULL 的 ms/token ÷ 当前方法的 ms/token。
# 4. 汇总 speedup 为各数据集 speedup 的算术平均值。
#
# 用法：
# python evaluation/eval_with_official_infinitebench.py \
#   --results_path \
#   results/exp6_accuracy/llama-3.1-8b-instruct/InfiniteBench-50samples \
#   --tasks \
#   code_debug \
#   kv_retrieval \
#   longbook_choice_eng \
#   longbook_qa_eng \
#   longdialogue_qa_eng \
#   math_find \
#   number_string \
#   passkey

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

INFINITEBENCH_DIR = Path(__file__).resolve().parent / "InfiniteBench"
sys.path.insert(0, str(INFINITEBENCH_DIR))

from compute_scores import get_score_one  # noqa: E402


METHOD_WIDTH = 115
SPEEDUP_WIDTH = 9
TASK_COUNT_WIDTH = 7
TABLE_WIDTH = 199


def build_label(
    task: str,
    answers: Any,
    options: Any = None,
) -> Any:
    """
    将 pred_accuracy.py 保存的 answers 字段转换为
    InfiniteBench 官方 get_score_one() 期望的标签格式。
    """
    if task in {"code_debug", "longbook_choice_eng"}:
        option_letters = "ABCD"

        if isinstance(answers, list):
            ans = answers[0] if answers else ""
        else:
            ans = answers

        if (
            isinstance(options, list)
            and ans in options
            and options.index(ans) < len(option_letters)
        ):
            letter = option_letters[options.index(ans)]
            return [ans, letter]

    return answers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--file_prefix', default='', help='Literal result filename prefix, e.g. [TEMP]')
    parser.add_argument('--expected_samples', type=int, default=50)

    parser.add_argument(
        "--results_path",
        type=str,
        required=True,
        help="结果 JSONL 文件所在目录",
    )

    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        required=True,
        help="需要评估的 InfiniteBench 任务",
    )

    return parser.parse_args()


def safe_mean(values: list[float]) -> float:
    """空列表返回0，否则返回算术平均值。"""
    if not values:
        return 0.0

    return float(np.mean(values))


def load_and_score(
    fpath: Path,
    task: str,
) -> dict[str, Any] | None:
    """
    读取一个 JSONL 结果文件并评分。

    评分解析失败的样本：
    - 仍计入样本总数；
    - 分数按0处理；
    - 效率指标仍正常统计。
    """
    scores: list[float] = []

    input_lens: list[float] = []
    prefill_times: list[float] = []
    decode_times: list[float] = []
    mstok_times: list[float] = []
    kv_ratios: list[float] = []

    total_samples = 0
    score_failures = 0
    failure_examples: list[dict[str, Any]] = []

    with fpath.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"{fpath.name} 第 {line_no} 行不是合法 JSON：{exc}"
                ) from exc

            if not isinstance(data, dict):
                raise RuntimeError(
                    f"{fpath.name} 第 {line_no} 行不是 JSON 对象"
                )

            total_samples += 1

            try:
                if "pred" not in data:
                    raise KeyError("缺少 pred 字段")

                if "answers" not in data:
                    raise KeyError("缺少 answers 字段")

                label = build_label(
                    task,
                    data["answers"],
                    data.get("options"),
                )

                score = get_score_one(
                    data["pred"],
                    label,
                    task,
                    "generic",
                )

                score = float(score)

                if not np.isfinite(score):
                    raise ValueError(
                        f"评分结果不是有限数值：{score}"
                    )

            except Exception as exc:
                score = 0.0
                score_failures += 1

                if len(failure_examples) < 5:
                    failure_examples.append(
                        {
                            "line_no": line_no,
                            "pred": data.get("pred"),
                            "error": str(exc),
                        }
                    )

            scores.append(score)

            if "input_len" in data:
                input_lens.append(float(data["input_len"]))

            if "prefill_ms" in data:
                prefill_times.append(float(data["prefill_ms"]))

            if "decode_ms" in data:
                decode_times.append(float(data["decode_ms"]))

            if "ms_per_token" in data:
                mstok_times.append(float(data["ms_per_token"]))

            if data.get("avg_kv_ratio") is not None:
                kv_ratios.append(float(data["avg_kv_ratio"]))

    if total_samples == 0:
        return None

    return {
        "score": 100.0 * safe_mean(scores),
        "num_samples": total_samples,
        "score_failures": score_failures,
        "failure_examples": failure_examples,
        "avg_input_len": safe_mean(input_lens),
        "avg_prefill_ms": safe_mean(prefill_times),
        "avg_decode_ms": safe_mean(decode_times),
        "avg_ms_per_token": safe_mean(mstok_times),
        "avg_kv_ratio": safe_mean(kv_ratios),
    }


def print_entry_row(
    label: str,
    entry: dict[str, Any],
    speedup: float | None,
) -> None:
    """打印单个方法的一行结果。"""
    kv_text = (
        f"{entry['avg_kv_ratio']:.1%}"
        if entry["avg_kv_ratio"] > 0
        else "-"
    )

    prefill_text = (
        f"{entry['avg_prefill_ms']:.0f}ms"
        if entry["avg_prefill_ms"] > 0
        else "-"
    )

    decode_text = (
        f"{entry['avg_decode_ms']:.0f}ms"
        if entry["avg_decode_ms"] > 0
        else "-"
    )

    mstok_text = (
        f"{entry['avg_ms_per_token']:.1f}"
        if entry["avg_ms_per_token"] > 0
        else "-"
    )

    speedup_text = (
        f"{speedup:.2f}x"
        if speedup is not None and speedup > 0
        else "-"
    )

    print(
        f"  {label:<{METHOD_WIDTH}} "
        f"{entry['score']:>7.2f} "
        f"{entry['num_samples']:>5} "
        f"{entry['avg_input_len']:>9.0f} "
        f"{prefill_text:>10} "
        f"{decode_text:>10} "
        f"{mstok_text:>8} "
        f"{speedup_text:>{SPEEDUP_WIDTH}} "
        f"{kv_text:>8}"
    )


def print_failure_info(
    method_label: str,
    entry: dict[str, Any],
) -> None:
    """打印评分解析失败信息。"""
    failures = int(entry.get("score_failures", 0))

    if failures <= 0:
        return

    print(
        f"    ↳ {method_label}: "
        f"{failures} 个样本评分解析失败，已按 0 分计入分母"
    )

    for example in entry.get("failure_examples", []):
        pred_text = repr(example["pred"])

        if len(pred_text) > 120:
            pred_text = pred_text[:117] + "..."

        print(
            f"      line={example['line_no']}, "
            f"pred={pred_text}, "
            f"error={example['error']}"
        )


def print_task_header(task: str) -> None:
    """打印单数据集表头。"""
    print(f"\n----- {task} -----")

    print(
        f"  {'method':<{METHOD_WIDTH}} "
        f"{'score':>7} "
        f"{'n':>5} "
        f"{'avg_len':>9} "
        f"{'prefill':>10} "
        f"{'decode':>10} "
        f"{'ms/tok':>8} "
        f"{'speedup':>{SPEEDUP_WIDTH}} "
        f"{'kv':>8}"
    )


def print_summary(
    grouped: dict[str, dict[str, dict[str, Any]]],
    requested_tasks: list[str],
    expected_samples: int = 50,
) -> None:
    """打印跨数据集汇总结果，并检查任务缺失与样本完整性。"""
    all_methods = sorted(
        {
            method
            for dataset_entries in grouped.values()
            for method in dataset_entries
        },
        key=lambda method: (
            method != "full",
            method,
        ),
    )

    print(f"\n{'=' * TABLE_WIDTH}")
    print(f"  InfiniteBench 平均（{len(grouped)} 个数据集）")
    print(f"{'=' * TABLE_WIDTH}")

    print(
        f"  {'method':<{METHOD_WIDTH}} "
        f"{'score':>7} "
        f"{'tasks':>{TASK_COUNT_WIDTH}} "
        f"{'':>9} "
        f"{'prefill':>10} "
        f"{'decode':>10} "
        f"{'ms/tok':>8} "
        f"{'speedup':>{SPEEDUP_WIDTH}} "
        f"{'kv':>8}"
    )

    for method in all_methods:
        scores: list[float] = []
        task_count = 0
        prefill_values: list[float] = []
        decode_values: list[float] = []
        mstok_values: list[float] = []
        speedup_values: list[float] = []
        kv_values: list[float] = []

        for dataset_entries in grouped.values():
            if method not in dataset_entries:
                continue

            entry = dataset_entries[method]
            task_count += 1
            scores.append(float(entry["score"]))

            if entry["avg_prefill_ms"] > 0:
                prefill_values.append(
                    float(entry["avg_prefill_ms"])
                )

            if entry["avg_decode_ms"] > 0:
                decode_values.append(
                    float(entry["avg_decode_ms"])
                )

            if entry["avg_ms_per_token"] > 0:
                mstok_values.append(
                    float(entry["avg_ms_per_token"])
                )

            if entry["avg_kv_ratio"] > 0:
                kv_values.append(
                    float(entry["avg_kv_ratio"])
                )

            full_entry = dataset_entries.get("full")

            if (
                full_entry is not None
                and full_entry["avg_ms_per_token"] > 0
                and entry["avg_ms_per_token"] > 0
            ):
                speedup_values.append(
                    float(full_entry["avg_ms_per_token"])
                    / float(entry["avg_ms_per_token"])
                )

        if not scores:
            continue

        prefill_text = (
            f"{safe_mean(prefill_values):.0f}ms"
            if prefill_values
            else "-"
        )

        decode_text = (
            f"{safe_mean(decode_values):.0f}ms"
            if decode_values
            else "-"
        )

        mstok_text = (
            f"{safe_mean(mstok_values):.1f}"
            if mstok_values
            else "-"
        )

        speedup_text = (
            f"{safe_mean(speedup_values):.2f}x"
            if speedup_values
            else "-"
        )

        kv_text = (
            f"{safe_mean(kv_values):.1%}"
            if kv_values
            else "-"
        )

        print(
            f"  {method:<{METHOD_WIDTH}} "
            f"{safe_mean(scores):>7.2f} "
            f"{task_count:>{TASK_COUNT_WIDTH}} "
            f"{'':>9} "
            f"{prefill_text:>10} "
            f"{decode_text:>10} "
            f"{mstok_text:>8} "
            f"{speedup_text:>{SPEEDUP_WIDTH}} "
            f"{kv_text:>8}"
        )

    print(f"{'=' * TABLE_WIDTH}")

    print(
        f"\n任务完整性检查 "
        f"（每个任务应有 {expected_samples} 个样本）:"
    )

    for method in all_methods:
        missing_tasks: list[str] = []
        incomplete_tasks: list[str] = []

        for task in requested_tasks:
            task_entries = grouped.get(task)

            if (
                task_entries is None
                or method not in task_entries
            ):
                missing_tasks.append(task)
                continue

            num_samples = int(
                task_entries[method]["num_samples"]
            )

            if num_samples != expected_samples:
                incomplete_tasks.append(
                    f"{task}({num_samples}/{expected_samples})"
                )

        if not missing_tasks and not incomplete_tasks:
            print(
                f"  {method}: "
                f"完整 ({len(requested_tasks)}/{len(requested_tasks)} 个任务，"
                f"每个任务 {expected_samples} 个样本)"
            )
            continue

        print(f"  {method}:")

        if missing_tasks:
            print(
                f"    缺少任务 ({len(missing_tasks)}): "
                f"{', '.join(missing_tasks)}"
            )

        if incomplete_tasks:
            print(
                f"    样本不完整 ({len(incomplete_tasks)}): "
                f"{', '.join(incomplete_tasks)}"
            )


def main() -> None:
    args = parse_args()

    results_path = Path(args.results_path)

    if not results_path.exists():
        raise FileNotFoundError(
            f"结果目录不存在：{results_path}"
        )

    grouped: dict[str, dict[str, dict[str, Any]]] = {}

    for task in args.tasks:
        filename_prefix = f'{args.file_prefix}{task}-'
        files = sorted(p for p in results_path.iterdir()
                       if p.is_file() and p.name.startswith(filename_prefix) and p.suffix == '.jsonl')

        if not files:
            print(f"⚠️ {task}: 未找到结果文件")
            continue

        task_entries: dict[str, dict[str, Any]] = {}

        for fpath in files:
            method_label = fpath.stem[len(filename_prefix):]

            entry = load_and_score(
                fpath,
                task,
            )

            if entry is None:
                continue

            task_entries[method_label] = entry

        if not task_entries:
            print(f"⚠️ {task}: 没有可用结果")
            continue

        grouped[task] = task_entries

        full_entry = task_entries.get("full")

        if (
            full_entry is not None
            and full_entry["avg_ms_per_token"] > 0
        ):
            full_mstok = float(
                full_entry["avg_ms_per_token"]
            )
        else:
            full_mstok = None

        print_task_header(task)

        ordered_methods = sorted(
            task_entries,
            key=lambda method: (
                method != "full",
                method,
            ),
        )

        for method_label in ordered_methods:
            entry = task_entries[method_label]
            method_mstok = float(
                entry["avg_ms_per_token"]
            )

            if (
                full_mstok is not None
                and method_mstok > 0
            ):
                speedup = full_mstok / method_mstok
            else:
                speedup = None

            entry["speedup_vs_full"] = speedup

            print_entry_row(
                method_label,
                entry,
                speedup,
            )

            #print_failure_info(method_label,entry,)

    if grouped:
        print_summary(
            grouped=grouped,
            requested_tasks=args.tasks,
            expected_samples=args.expected_samples,
        )
    else:
        print("没有找到任何可评估结果")


if __name__ == "__main__":
    main()
