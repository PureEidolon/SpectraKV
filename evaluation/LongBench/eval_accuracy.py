#eval.py

import os
import json
import argparse
import numpy as np

import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from metrics import (
    qa_f1_score, rouge_zh_score, qa_f1_zh_score, rouge_score,
    classification_score, retrieval_score, retrieval_zh_score,
    count_score, code_sim_score,
)

dataset2metric = {
    "narrativeqa": qa_f1_score,
    "qasper": qa_f1_score,
    "multifieldqa_en": qa_f1_score,
    "multifieldqa_zh": qa_f1_zh_score,
    "hotpotqa": qa_f1_score,
    "2wikimqa": qa_f1_score,
    "musique": qa_f1_score,
    "dureader": rouge_zh_score,
    "gov_report": rouge_score,
    "qmsum": rouge_score,
    "multi_news": rouge_score,
    "vcsum": rouge_zh_score,
    "trec": classification_score,
    "triviaqa": qa_f1_score,
    "samsum": rouge_score,
    "lsht": classification_score,
    "passage_retrieval_en": retrieval_score,
    "passage_count": count_score,
    "passage_retrieval_zh": retrieval_zh_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
}


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--e", action="store_true", help="Evaluate on LongBench-E")
    parser.add_argument("--results_path", type=str, default=None)
    parser.add_argument("--datasets", type=str, nargs="+", default=None,
                        help="Only evaluate these datasets")
    return parser.parse_args(args)


def scorer_e(dataset, predictions, answers, lengths, all_classes):
    scores = {"0-4k": [], "4-8k": [], "8k+": []}
    INFINITEBENCH_STRUCTURED = {"code_debug", "longbook_choice_eng", "code_run"}
    for prediction, ground_truths, length in zip(predictions, answers, lengths):
        score = 0.0
        if dataset in ["trec", "triviaqa", "samsum", "lsht"]:
            prediction = prediction.lstrip("\n").split("\n")[0]
        for ground_truth in ground_truths:
            gt_arg = ground_truth if dataset in INFINITEBENCH_STRUCTURED else str(ground_truth)
            score = max(
                score,
                dataset2metric[dataset](prediction, gt_arg, all_classes=all_classes),
            )
        if length < 4000:
            scores["0-4k"].append(score)
        elif length < 8000:
            scores["4-8k"].append(score)
        else:
            scores["8k+"].append(score)
    for key in scores.keys():
        scores[key] = round(100 * np.mean(scores[key]), 2)
    return scores


def scorer(dataset, predictions, answers, all_classes, correct_letters=None):
    total_score = 0.0
    for idx, (prediction, ground_truths) in enumerate(zip(predictions, answers)):
        score = 0.0
        prediction = (
            prediction.split(".assistant")[0]
            .split("\n\nQuestion")[0]
            .split("</s>")[0]
            .split("(Document")[0]
            .split("\n\nQuestion")[0]
            .split("\n\nAnswer")[0]
            .split("(Passage")[0]
            .strip()
        )
        if dataset in ["trec", "triviaqa", "samsum", "lsht"]:
            prediction = prediction.lstrip("\n").split("\n")[0]
        if dataset in ["multifieldqa_zh", "dureader"]:
            prediction = prediction.split("问题：")[0].strip()
        if dataset in ["lsht"]:
            prediction = prediction.split("新闻内容：")[0].strip()
        if dataset in ["passage_retrieval_zh"]:
            prediction = prediction.split("请问")[0].split("提示")[0].strip()

        kwargs = {"all_classes": all_classes}
        if correct_letters is not None:
            kwargs["correct_letter"] = correct_letters[idx]

        for ground_truth in ground_truths:
            if dataset in ["code_debug", "longbook_choice_eng"]:
                # 官方函数期望 [fn_name/text, letter] 结构
                correct_letter = kwargs.get("correct_letter")
                gt_arg = [ground_truth, correct_letter]
            elif dataset == "code_run":
                gt_arg = ground_truth  # code_run_score 内部会自动处理 list
            else:
                gt_arg = str(ground_truth)
            score = max(
                score,
                dataset2metric[dataset](prediction, gt_arg, **kwargs),
            )
        total_score += score
    return round(100 * total_score / len(predictions), 2)



if __name__ == "__main__":
    args = parse_args()
    scores = dict()
    grouped = {}

    if args.results_path:
        path = args.results_path
    else:
        if args.e:
            path = f"pred_e/{args.model}/"
        else:
            path = f"pred/{args.model}/"

    all_files = os.listdir(path)
    all_files.sort()

    # 按数据集分组文件
    dataset_files = {}
    for filename in all_files:
        if not filename.endswith("jsonl"):
            continue
        dataset = filename.split("-")[0]
        if dataset == "repobench":
            dataset = "repobench-p"
        if args.datasets and dataset not in args.datasets:
            continue
        if dataset not in dataset_files:
            dataset_files[dataset] = []
        dataset_files[dataset].append(filename)

    print(f"\n找到 {len(dataset_files)} 个数据集, "
          f"{sum(len(v) for v in dataset_files.values())} 个结果文件\n")

    # 逐数据集评估并立即打印
    for ds_idx, (dataset, files) in enumerate(sorted(dataset_files.items()), 1):
        if dataset not in dataset2metric:
            print(f"⚠️ {dataset} 无对应 metric，跳过")
            continue

        grouped[dataset] = {}

        for filename in sorted(files):
            predictions, answers, lengths = [], [], []
            input_lens, prefill_times, decode_times, attn_times, kv_ratios = [], [], [], [], []
            correct_letters = []

            with open(f"{path}{filename}", "r", encoding="utf-8") as f:
                content = f.read()

            decoder = json.JSONDecoder()
            pos = 0
            while pos < len(content):
                s = content[pos:].lstrip()
                if not s:
                    break
                try:
                    data, end = decoder.raw_decode(s)
                except json.JSONDecodeError:
                    pos += 1
                    continue
                pos += end + (len(content[pos:]) - len(s))

                predictions.append(data["pred"])
                answers.append(data["answers"])
                all_classes = data.get("all_classes")
                correct_letters.append(data.get("correct_letter"))
                if "length" in data:
                    lengths.append(data["length"])
                if "input_len" in data:
                    input_lens.append(data["input_len"])
                if "prefill_ms" in data:
                    prefill_times.append(data["prefill_ms"])
                if "decode_ms" in data:
                    decode_times.append(data["decode_ms"])
                if "ms_per_token" in data:
                    attn_times.append(data["ms_per_token"])
                if "avg_kv_ratio" in data:
                    kv_ratios.append(data["avg_kv_ratio"])

            if len(predictions) == 0:
                continue

            if args.e:
                score = scorer_e(dataset, predictions, answers, lengths, all_classes)
            else:
                score = scorer(dataset, predictions, answers, all_classes, correct_letters)

            method_label = filename.replace(f"{dataset}-", "").replace(".jsonl", "")
            entry = {
                "score": score,
                "num_samples": len(predictions),
                "avg_input_len": round(np.mean(input_lens), 0) if input_lens else 0,
                "avg_prefill_ms": round(np.mean(prefill_times), 1) if prefill_times else 0,
                "avg_decode_ms": round(np.mean(decode_times), 1) if decode_times else 0,
                "avg_ms_per_token": round(np.mean(attn_times), 2) if attn_times else 0,
                "avg_kv_ratio": round(np.mean(kv_ratios), 4) if kv_ratios else 0,
            }
            grouped[dataset][method_label] = entry
            scores[filename] = entry

        # 立即打印该数据集结果
        if grouped[dataset]:
            methods = grouped[dataset]
            print(f"[{ds_idx}/{len(dataset_files)}] ===== {dataset} =====")
            print(
                f"  {'method':<45} {'score':>7} {'n':>5} {'avg_len':>9} {'prefill':>10} {'decode':>10} {'ms/tok':>8} {'kv':>8}")
            print(f"  {'-' * 95}")
            for ml in sorted(methods.keys()):
                e = methods[ml]
                kv_s = f"{e['avg_kv_ratio']:.1%}" if e['avg_kv_ratio'] > 0 else "-"
                pf_s = f"{e['avg_prefill_ms']:.0f}ms" if e['avg_prefill_ms'] > 0 else "-"
                dc_s = f"{e['avg_decode_ms']:.0f}ms" if e['avg_decode_ms'] > 0 else "-"
                mt_s = f"{e['avg_ms_per_token']:.1f}" if e['avg_ms_per_token'] > 0 else "-"
                print(f"  {ml:<45} {e['score']:>7.2f} {e['num_samples']:>5} "
                      f"{e['avg_input_len']:>9.0f} {pf_s:>10} {dc_s:>10} {mt_s:>8} {kv_s:>8}")
            print()

    # 最终汇总表
    print(f"\n{'=' * 110}")
    print(f"  最终汇总（{len(grouped)} 个数据集）")
    print(f"{'=' * 110}")

    # 收集所有方法名
    all_methods = set()
    for ds in grouped.values():
        all_methods.update(ds.keys())
    all_methods = sorted(all_methods)











    # ============ 最终汇总：按 LongBench / InfiniteBench 分组 ============
    LONGBENCH = {
        "narrativeqa", "qasper", "multifieldqa_en", "multifieldqa_zh",
        "hotpotqa", "2wikimqa", "musique", "dureader",
        "gov_report", "qmsum", "multi_news", "vcsum",
        "trec", "triviaqa", "samsum", "lsht",
        "passage_count", "passage_retrieval_en", "passage_retrieval_zh",
        "lcc", "repobench-p",
    }
    INFINITEBENCH = {
        "longbook_qa_eng", "longbook_choice_eng", "longbook_sum_eng",
        "longbook_qa_chn", "longdialogue_qa_eng",
        "math_find", "math_calc", "code_run", "code_debug",
        "kv_retrieval", "passkey", "number_string",
    }

    all_datasets = sorted(grouped.keys())
    lb_datasets = [ds for ds in all_datasets if ds in LONGBENCH]
    ib_datasets = [ds for ds in all_datasets if ds in INFINITEBENCH]
    other_datasets = [ds for ds in all_datasets if ds not in LONGBENCH and ds not in INFINITEBENCH]


    def print_dataset_group(title, datasets):
        if not datasets:
            return
        method_agg = {m: {"scores": [], "prefill": [], "decode": [], "mstok": [], "kv": []}
                      for m in all_methods}

        print(f"\n{'=' * 120}")
        print(f"  📊 {title}（{len(datasets)} 个数据集）")
        print(f"{'=' * 120}")

        for ds in datasets:
            print(f"\n  ----- {ds} -----")
            print(
                f"  {'method':<45} {'score':>7} {'n':>5} {'avg_len':>9} {'prefill':>10} {'decode':>10} {'ms/tok':>8} {'kv':>8}")
            for m in all_methods:
                if m not in grouped[ds]:
                    continue
                e = grouped[ds][m]
                kv_s = f"{e['avg_kv_ratio']:.1%}" if e.get('avg_kv_ratio', 0) > 0 else "-"
                pf_s = f"{e['avg_prefill_ms']:.0f}ms" if e.get('avg_prefill_ms', 0) > 0 else "-"
                dc_s = f"{e['avg_decode_ms']:.0f}ms" if e.get('avg_decode_ms', 0) > 0 else "-"
                mt_s = f"{e['avg_ms_per_token']:.1f}" if e.get('avg_ms_per_token', 0) > 0 else "-"
                print(f"  {m:<45} {e['score']:>7.2f} {e['num_samples']:>5} "
                      f"{e['avg_input_len']:>9.0f} {pf_s:>10} {dc_s:>10} {mt_s:>8} {kv_s:>8}")

                method_agg[m]["scores"].append(e['score'])
                if e.get('avg_prefill_ms', 0) > 0: method_agg[m]["prefill"].append(e['avg_prefill_ms'])
                if e.get('avg_decode_ms', 0) > 0: method_agg[m]["decode"].append(e['avg_decode_ms'])
                if e.get('avg_ms_per_token', 0) > 0: method_agg[m]["mstok"].append(e['avg_ms_per_token'])
                if e.get('avg_kv_ratio', 0) > 0: method_agg[m]["kv"].append(e['avg_kv_ratio'])

        print(f"\n  {'=' * 115}")
        print(f"  {title} 平均")
        print(f"  {'method':<45} {'score':>7} {'':>5} {'':>9} {'prefill':>10} {'decode':>10} {'ms/tok':>8} {'kv':>8}")
        print(f"  {'-' * 105}")
        for m in all_methods:
            a = method_agg[m]
            if not a["scores"]:
                continue
            pf_s = f"{np.mean(a['prefill']):.0f}ms" if a['prefill'] else "-"
            dc_s = f"{np.mean(a['decode']):.0f}ms" if a['decode'] else "-"
            mt_s = f"{np.mean(a['mstok']):.1f}" if a['mstok'] else "-"
            kv_s = f"{np.mean(a['kv']):.1%}" if a['kv'] else "-"
            print(f"  {m:<45} {np.mean(a['scores']):>7.2f} {'':>5} {'':>9} {pf_s:>10} {dc_s:>10} {mt_s:>8} {kv_s:>8}")


    print_dataset_group("LongBench", lb_datasets)
    print_dataset_group("InfiniteBench", ib_datasets)
    if other_datasets:
        print_dataset_group("Other", other_datasets)

    # 总平均
    print(f"\n{'=' * 120}")
    print(f"  📊 全部数据集平均")
    print(f"{'=' * 120}")
    print(f"  {'method':<45} {'score':>7} {'datasets':>9} {'prefill':>10} {'decode':>10} {'ms/tok':>8} {'kv':>8}")
    print(f"  {'-' * 105}")
    for m in all_methods:
        all_s, all_pf, all_dc, all_mt, all_kv = [], [], [], [], []
        for ds in all_datasets:
            if m in grouped[ds]:
                e = grouped[ds][m]
                all_s.append(e['score'])
                if e.get('avg_prefill_ms', 0) > 0: all_pf.append(e['avg_prefill_ms'])
                if e.get('avg_decode_ms', 0) > 0: all_dc.append(e['avg_decode_ms'])
                if e.get('avg_ms_per_token', 0) > 0: all_mt.append(e['avg_ms_per_token'])
                if e.get('avg_kv_ratio', 0) > 0: all_kv.append(e['avg_kv_ratio'])
        if all_s:
            pf_s = f"{np.mean(all_pf):.0f}ms" if all_pf else "-"
            dc_s = f"{np.mean(all_dc):.0f}ms" if all_dc else "-"
            mt_s = f"{np.mean(all_mt):.1f}" if all_mt else "-"
            kv_s = f"{np.mean(all_kv):.1%}" if all_kv else "-"
            print(f"  {m:<45} {np.mean(all_s):>7.2f} {len(all_s):>9} {pf_s:>10} {dc_s:>10} {mt_s:>8} {kv_s:>8}")
    print(f"{'=' * 120}")


















    # 保存 JSON
    if args.results_path:
        out_path = os.path.join(args.results_path, "result.json")
    else:
        if args.e:
            out_path = f"pred_e/{args.model}/result.json"
        else:
            out_path = f"pred/{args.model}/result.json"

    save_data = {
        "per_dataset": grouped,
        "summary": {
            m: {
                "avg_score": round(np.mean([grouped[ds][m]['score'] for ds in grouped if m in grouped[ds]]), 2),
                "num_datasets": sum(1 for ds in grouped if m in grouped[ds]),
            }
            for m in all_methods
        }
    }
    with open(out_path, "w") as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)
    print(f"\n📁 结果保存: {out_path}")
