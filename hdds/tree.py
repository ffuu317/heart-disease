"""C4.5 风格决策树（信息增益率 + 连续/有序阈值二分 + 验证集 REP 剪枝）。

从零实现，不依赖 sklearn。
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Optional, Sequence

from .schema import CLASS_KEY, FEATURE_BY_KEY, FEATURE_KEYS


def _entropy(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total == 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c:
            p = c / total
            h -= p * math.log2(p)
    return h


class DecisionTree:
    """每个内部节点对某个有序特征做一次二分（value <= cut 走左子树）。"""

    def __init__(self, max_depth: int = 12, min_samples_leaf: int = 6,
                 min_gain: float = 1e-4, alpha: float = 0.5):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_gain = min_gain
        self.alpha = alpha
        self.root: Optional[dict] = None
        self.keys = FEATURE_KEYS
        self._importance: dict[str, float] = {}

    # ---------- 训练 ----------
    def fit(self, X: Sequence[dict[str, int]], y: Sequence[int],
            keys: Sequence[str] = FEATURE_KEYS) -> "DecisionTree":
        self.keys = tuple(keys)
        self.root = self._build(list(range(len(y))), X, y, depth=0)
        return self

    def _leaf(self, idx: Sequence[int], y: Sequence[int]) -> dict:
        dist = Counter(y[i] for i in idx)
        n0, n1 = dist.get(0, 0), dist.get(1, 0)
        return {"leaf": 1, "p": (n1 + self.alpha) / (n0 + n1 + 2 * self.alpha),
                "n": len(idx), "dist": [n0, n1]}

    def _build(self, idx: list[int], X: Sequence[dict[str, int]], y: Sequence[int],
               depth: int) -> dict:
        labels = [y[i] for i in idx]
        dist = Counter(labels)
        if len(dist) <= 1 or depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return self._leaf(idx, y)

        parent_h = _entropy([dist.get(0, 0), dist.get(1, 0)])
        best = None
        for key in self.keys:
            values = sorted({X[i][key] for i in idx})
            if len(values) < 2:
                continue
            for cut in values[:-1]:
                left = [i for i in idx if X[i][key] <= cut]
                right = [i for i in idx if X[i][key] > cut]
                if len(left) < self.min_samples_leaf or len(right) < self.min_samples_leaf:
                    continue
                cl = Counter(y[i] for i in left)
                cr = Counter(y[i] for i in right)
                n = len(idx)
                h_after = (len(left) * _entropy([cl.get(0, 0), cl.get(1, 0)])
                           + len(right) * _entropy([cr.get(0, 0), cr.get(1, 0)])) / n
                gain = parent_h - h_after
                if gain <= 0:
                    continue
                split_info = max(_entropy([len(left), len(right)]), 1e-9)
                ratio = gain / split_info
                if ratio < self.min_gain:
                    continue
                cand = (ratio, gain, key, cut, left, right)
                if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                    best = cand

        if best is None:
            return self._leaf(idx, y)

        ratio, gain, key, cut, left, right = best
        self._importance[key] = self._importance.get(key, 0.0) + ratio * len(idx)
        return {
            "leaf": 0,
            "key": key,
            "cut": cut,
            "gain_ratio": ratio,
            "n": len(idx),
            "left": self._build(left, X, y, depth + 1),
            "right": self._build(right, X, y, depth + 1),
        }

    # ---------- 预测 ----------
    def _walk(self, node: dict, row: dict[str, int]) -> dict:
        while not node["leaf"]:
            node = node["left"] if row[node["key"]] <= node["cut"] else node["right"]
        return node

    def predict_proba(self, X: Sequence[dict[str, int]]) -> list[float]:
        if self.root is None:
            raise RuntimeError("模型尚未训练")
        return [self._walk(self.root, row)["p"] for row in X]

    def predict(self, X: Sequence[dict[str, int]], threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    # ---------- 剪枝：用验证集自底向上做 REP ----------
    def prune(self, X_val: Sequence[dict[str, int]], y_val: Sequence[int]) -> int:
        """把子树替换为叶子，若验证集误差不升则保留剪枝；返回剪掉的节点数。"""
        if self.root is None:
            return 0
        removed = 0

        def rec(node: dict) -> dict:
            nonlocal removed
            if node["leaf"]:
                return node
            node["left"] = rec(node["left"])
            node["right"] = rec(node["right"])
            rows = [i for i, row in enumerate(X_val)
                    if self._reaches(node, row)]
            if not rows:
                return node
            errors_sub = sum(1 for i in rows
                             if int(self._walk(node, X_val[i])["p"] >= 0.5) != y_val[i])
            leaf = self._leaf(rows, y_val)
            leaf["p"] = (sum(y_val[i] for i in rows) + self.alpha) / (len(rows) + 2 * self.alpha)
            errors_leaf = sum(1 for i in rows
                              if int(leaf["p"] >= 0.5) != y_val[i])
            if errors_leaf <= errors_sub:
                leaf["n"] = sum(n["n"] for n in self._leaves(node))
                removed += 1
                return leaf
            return node

        self.root = rec(self.root)
        return removed

    def _leaves(self, node: dict):
        if node["leaf"]:
            yield node
        else:
            yield from self._leaves(node["left"])
            yield from self._leaves(node["right"])

    def _reaches(self, node: dict, row: dict[str, int]) -> bool:
        """判断样本是否会经过 node（用于按子集统计）。"""
        cur = self.root
        while cur is not node:
            if cur["leaf"]:
                return False
            cur = cur["left"] if row[cur["key"]] <= cur["cut"] else cur["right"]
        return True

    # ---------- 解释 ----------
    def rules(self) -> list[str]:
        out: list[str] = []

        def rec(node: dict, conds: list[str]):
            if node["leaf"]:
                verdict = "有心脏病" if node["p"] >= 0.5 else "无心脏病"
                premise = " 且 ".join(conds) if conds else "（默认）"
                out.append(f"IF {premise} THEN {verdict}（置信度 {node['p']:.2f}，样本 {node['n']}）")
                return
            f = FEATURE_BY_KEY.get(node["key"])
            if f is None:
                name, cut_label = node["key"], str(node["cut"])
                rec(node["left"], conds + [f"{name} ≤ {cut_label}"])
                rec(node["right"], conds + [f"{name} > {cut_label}"])
            elif f.kind == "categorical":
                chosen = "{" + "、".join(f.labels[: node["cut"] + 1]) + "}"
                rec(node["left"], conds + [f"{f.name} ∈ {chosen}"])
                rec(node["right"], conds + [f"{f.name} ∉ {chosen}"])
            else:
                cut_label = f.split_label(node["cut"])
                rec(node["left"], conds + [f"{f.name} ≤ {cut_label}"])
                rec(node["right"], conds + [f"{f.name} > {cut_label}"])

        assert self.root is not None
        rec(self.root, [])
        return out

    def importance(self) -> list[tuple[str, float]]:
        total = sum(self._importance.values()) or 1.0
        return sorted(((k, v / total) for k, v in self._importance.items()),
                      key=lambda kv: -kv[1])

    def describe(self) -> dict:
        assert self.root is not None
        leaves = list(self._leaves(self.root))
        internal = 1

        def count(node: dict) -> int:
            if node["leaf"]:
                return 0
            return 1 + count(node["left"]) + count(node["right"])

        internal = count(self.root)
        depth = self._depth(self.root)
        return {"type": "DecisionTree", "nodes": internal + len(leaves),
                "leaves": len(leaves), "internal": internal, "depth": depth}

    def _depth(self, node: dict) -> int:
        if node["leaf"]:
            return 0
        return 1 + max(self._depth(node["left"]), self._depth(node["right"]))