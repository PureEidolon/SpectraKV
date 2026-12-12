# evaluation/InfiniteBench/simple_rouge.py
#
# 轻量级 ROUGE-L 实现，替代 evaluate.load("rouge")

def _lcs_length(a, b):
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i-1] == b[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    return dp[m][n]


class SimpleRougeScorer:
    def compute(self, predictions, references, use_aggregator=False):
        rouge_l_scores = []
        for pred, ref in zip(predictions, references):
            if isinstance(pred, list):
                pred = pred[0] if pred else ""
            if isinstance(ref, list):
                ref = ref[0] if ref else ""
            pred_tokens = pred.split()
            ref_tokens = ref.split()
            if len(pred_tokens) == 0 or len(ref_tokens) == 0:
                rouge_l_scores.append(0.0)
                continue
            lcs = _lcs_length(pred_tokens, ref_tokens)
            precision = lcs / len(pred_tokens)
            recall = lcs / len(ref_tokens)
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            rouge_l_scores.append(f1)
        return {"rougeLsum": rouge_l_scores}