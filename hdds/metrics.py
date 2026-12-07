"""分类评价指标（纯 Python 实现，不依赖 sklearn）。"""
from __future__ import annotations

import random
from typing import Callable, Sequence


def confusion(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, int]:
    tp = fp = tn = fn = 0
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            tp += 1
        elif t == 0 and p == 1:
            fp += 1
        elif t == 0 and p == 0:
            tn += 1
        elif t == 1 and p == 0:
            fn += 1
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if not y_true:
        return 0.0
    return sum(int(t == p) for t, p in zip(y_true, y_pred)) / len(y_true)


def precision(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    return tp / (tp + fp) if tp + fp else 0.0


def recall(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    return tp / (tp + fn) if tp + fn else 0.0


def specificity(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    return tn / (tn + fp) if tn + fp else 0.0


def f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    p, r = precision(y_true, y_pred), recall(y_true, y_pred)
    return 2 * p * r / (p + r) if p + r else 0.0


def auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """秩和公式计算 AUC，自动处理并列分数。"""
    pairs = list(zip(scores, y_true))
    n_pos = sum(1 for _, t in pairs if t == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = sorted(range(len(pairs)), key=lambda i: pairs[i][0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and pairs[order[j + 1]][0] == pairs[order[i]][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    rank_sum = sum(r for r, (_, t) in zip(ranks, pairs) if t == 1)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def roc_points(y_true: Sequence[int], scores: Sequence[float]) -> list[tuple[float, float]]:
    """返回 ROC 折线点（按 FPR 升序），包含 (0,0) 与 (1,1)。"""
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return [(0.0, 0.0), (1.0, 1.0)]
    thresholds = sorted(set(scores), reverse=True)
    points = [(0.0, 0.0)]
    tp = fp = 0
    for thr in thresholds:
        tp = sum(1 for s, t in zip(scores, y_true) if s >= thr and t == 1)
        fp = sum(1 for s, t in zip(scores, y_true) if s >= thr and t == 0)
        points.append((fp / n_neg, tp / n_pos))
    points.append((1.0, 1.0))
    # 同一 FPR 只保留最大 TPR，保证折线单调
    best: dict[float, float] = {}
    for fpr, tpr in points:
        if fpr not in best or tpr > best[fpr]:
            best[fpr] = tpr
    return sorted(best.items())


def bootstrap_ci(y_true: Sequence[int], y_pred: Sequence[int],
                 metric: Callable[[Sequence[int], Sequence[int]], float] = accuracy,
                 n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0
    values = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        values.append(metric([y_true[i] for i in idx], [y_pred[i] for i in idx]))
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def summarize(y_true: Sequence[int], scores: Sequence[float], threshold: float = 0.5) -> dict:
    pred = [1 if s >= threshold else 0 for s in scores]
    cm = confusion(y_true, pred)
    return {
        "accuracy": accuracy(y_true, pred),
        "precision": precision(y_true, pred),
        "recall": recall(y_true, pred),
        "specificity": specificity(y_true, pred),
        "f1": f1(y_true, pred),
        "auc": auc(y_true, scores),
        "threshold": threshold,
        **cm,
    }