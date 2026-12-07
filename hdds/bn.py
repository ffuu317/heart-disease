"""贝叶斯网络：Chow-Liu/TAN 结构学习、拉普拉斯平滑参数学习、变量消元精确推理。

所有核心机制均为从零实现，不依赖任何概率图模型库。
"""
from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict
from typing import Iterable, Optional, Sequence

from .schema import CLASS_KEY, CLASS_VALUES, DOMAINS, FEATURES, FEATURE_KEYS


def _entropy_from_counts(counts: Iterable[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c:
            p = c / total
            h -= p * math.log2(p)
    return h


def mutual_info(x: Sequence[int], y: Sequence[int], nx: int, ny: int) -> float:
    """离散变量互信息 I(X;Y)，单位 bit。"""
    n = len(x)
    if n == 0:
        return 0.0
    joint = Counter(zip(x, y))
    cx = Counter(x)
    cy = Counter(y)
    mi = 0.0
    for (a, b), c in joint.items():
        pxy = c / n
        mi += pxy * math.log2(pxy / ((cx[a] / n) * (cy[b] / n)))
    return max(mi, 0.0)


def _feature_mi_matrix(X: Sequence[dict[str, int]], keys: Sequence[str]) -> dict[tuple[str, str], float]:
    mi: dict[tuple[str, str], float] = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            mi[(a, b)] = mutual_info([r[a] for r in X], [r[b] for r in X],
                                     DOMAINS[a], DOMAINS[b])
    return mi


def _feature_class_mi(X: Sequence[dict[str, int]], y: Sequence[int], key: str) -> float:
    return mutual_info([r[key] for r in X], list(y), DOMAINS[key], 2)


def naive_bayes_structure(keys: Sequence[str] = FEATURE_KEYS) -> dict[str, list[str]]:
    return {k: [CLASS_KEY] for k in keys}


def tan_structure(X: Sequence[dict[str, int]], y: Sequence[int],
                  keys: Sequence[str] = FEATURE_KEYS):
    """TAN 结构：先以互信息为权重建最大生成树，再把类别节点接到每个特征。

    返回 (parents, mi_edges, root, class_mi)。
    """
    mi = _feature_mi_matrix(X, keys)
    # Kruskal 最大生成树
    parent = {k: k for k in keys}

    def find(a: str) -> str:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: str, b: str) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    tree_edges: list[tuple[str, str]] = []
    for (a, b), w in sorted(mi.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])):
        if union(a, b):
            tree_edges.append((a, b))
    if len(tree_edges) != len(keys) - 1:
        raise RuntimeError("最大生成树构造失败（图不连通）")

    adjacency: dict[str, list[str]] = {k: [] for k in keys}
    for a, b in tree_edges:
        adjacency[a].append(b)
        adjacency[b].append(a)

    class_mi = {k: _feature_class_mi(X, y, k) for k in keys}
    root = max(keys, key=lambda k: (class_mi[k], -FEATURE_KEYS.index(k)))

    # 以 root 为根定向
    oriented: list[tuple[str, str]] = []
    parents: dict[str, list[str]] = {k: [CLASS_KEY] for k in keys}
    seen = {root}
    queue = [root]
    while queue:
        u = queue.pop(0)
        for v in sorted(adjacency[u]):
            if v in seen:
                continue
            seen.add(v)
            parents[v].append(u)
            oriented.append((u, v))
            queue.append(v)

    return parents, oriented, root, class_mi


class Factor:
    """离散因子：scope 内变量的一种取值组合对应一个非负数。"""

    __slots__ = ("scope", "table", "domains")

    def __init__(self, scope: Sequence[str], table: dict[tuple[int, ...], float],
                 domains: dict[str, int]):
        self.scope = tuple(scope)
        self.table = table
        self.domains = domains

    def restrict(self, var: str, value: int) -> "Factor":
        if var not in self.scope:
            return self
        idx = self.scope.index(var)
        new_scope = self.scope[:idx] + self.scope[idx + 1:]
        new_table: dict[tuple[int, ...], float] = {}
        for assign, p in self.table.items():
            if assign[idx] == value:
                new_table[assign[:idx] + assign[idx + 1:]] = p
        return Factor(new_scope, new_table, self.domains)

    def multiply(self, other: "Factor") -> "Factor":
        scope = self.scope + tuple(v for v in other.scope if v not in self.scope)
        pos1 = [scope.index(v) for v in self.scope]
        pos2 = [scope.index(v) for v in other.scope]
        sizes = [self.domains[v] for v in scope]
        table: dict[tuple[int, ...], float] = {}
        for assign in itertools.product(*(range(s) for s in sizes)):
            k1 = tuple(assign[i] for i in pos1)
            k2 = tuple(assign[i] for i in pos2)
            table[assign] = self.table[k1] * other.table[k2]
        return Factor(scope, table, self.domains)

    def sum_out(self, var: str) -> "Factor":
        idx = self.scope.index(var)
        new_scope = self.scope[:idx] + self.scope[idx + 1:]
        new_table: dict[tuple[int, ...], float] = defaultdict(float)
        for assign, p in self.table.items():
            new_table[assign[:idx] + assign[idx + 1:]] += p
        return Factor(new_scope, dict(new_table), self.domains)


def _min_fill_order(scopes: Sequence[Sequence[str]], hidden: Iterable[str]) -> list[str]:
    """最小填充启发式消元顺序。"""
    remaining = set(hidden)
    adjacency: dict[str, set[str]] = defaultdict(set)
    for scope in scopes:
        for a, b in itertools.combinations(scope, 2):
            adjacency[a].add(b)
            adjacency[b].add(a)

    order: list[str] = []
    while remaining:
        def fill(v: str) -> int:
            neigh = [n for n in adjacency[v] if n in remaining]
            return sum(1 for a, b in itertools.combinations(neigh, 2) if b not in adjacency[a])

        v = min(remaining, key=lambda x: (fill(x), len(adjacency[x] & remaining), x))
        order.append(v)
        neigh = [n for n in adjacency[v] if n in remaining]
        for a, b in itertools.combinations(neigh, 2):
            adjacency[a].add(b)
            adjacency[b].add(a)
        remaining.remove(v)
    return order


class BayesianNetwork:
    """TAN / 朴素贝叶斯网络。

    节点：类别节点 heart_disease + 13 个证据节点。
    参数：每个节点在给定父节点取值下的条件概率表（拉普拉斯平滑）。
    推理：变量消元（精确后验）。
    """

    def __init__(self, features: Sequence = FEATURES, parents: Optional[dict[str, list[str]]] = None,
                 alpha: float = 1.0):
        self.features = tuple(features)
        self.keys = tuple(f.key for f in features)
        self.alpha = alpha
        self.parents = parents or naive_bayes_structure(self.keys)
        self.domains = {f.key: f.size for f in features}
        self.domains[CLASS_KEY] = len(CLASS_VALUES)
        self.prior: dict[int, float] = {}
        self.cpts: dict[str, dict[tuple[int, ...], tuple[float, ...]]] = {}
        self.class_counts: list[int] = []
        self.structure_edges: list[tuple[str, str]] = []
        self.root: Optional[str] = None
        self.mi_edges: list[tuple[str, str, float]] = []
        self.class_mi: dict[str, float] = {}

    # ---------- 学习 ----------
    def fit(self, X: Sequence[dict[str, int]], y: Sequence[int]) -> "BayesianNetwork":
        n = len(y)
        counts = Counter(y)
        self.class_counts = [counts.get(0, 0), counts.get(1, 0)]
        self.prior = {
            c: (self.class_counts[c] + self.alpha) / (n + self.alpha * 2)
            for c in (0, 1)
        }

        self.cpts = {}
        for key in self.keys:
            scope = [CLASS_KEY] + [p for p in self.parents[key] if p != CLASS_KEY]
            table_counts: dict[tuple[int, ...], list[int]] = defaultdict(
                lambda: [0] * self.domains[key])
            # 预先枚举所有父组合，避免测试时遇到训练集未出现的父配置
            parent_domains = [self.domains[p] for p in scope[1:]]
            for c in (0, 1):
                for combo in itertools.product(*(range(d) for d in parent_domains)):
                    table_counts[(c,) + combo] = [0] * self.domains[key]
            for row, label in zip(X, y):
                assign = tuple([label] + [row[p] for p in scope[1:]])
                table_counts[assign][row[key]] += 1
            cpt: dict[tuple[int, ...], tuple[float, ...]] = {}
            for assign, vals in table_counts.items():
                total = sum(vals) + self.alpha * self.domains[key]
                cpt[assign] = tuple((v + self.alpha) / total for v in vals)
            self.cpts[key] = cpt

        self.structure_edges = [(p, key) for key in self.keys for p in self.parents[key]]
        self.structure_edges = [(a, b) for a, b in self.structure_edges if a != b]
        return self

    # ---------- 推理 ----------
    def _all_factors(self) -> list[Factor]:
        factors = [Factor((CLASS_KEY,), {(c,): p for c, p in self.prior.items()}, self.domains)]
        for key in self.keys:
            scope = [CLASS_KEY] + [p for p in self.parents[key] if p != CLASS_KEY] + [key]
            table = {}
            for assign, probs in self.cpts[key].items():
                for value, p in enumerate(probs):
                    table[assign + (value,)] = p
            factors.append(Factor(scope, table, self.domains))
        return factors

    def joint(self, evidence: dict[str, int]) -> Factor:
        """返回未归一化的 P(heart_disease, evidence)。"""
        factors = self._all_factors()
        ev = {k: v for k, v in evidence.items() if k in self.domains}
        for key, value in ev.items():
            factors = [f.restrict(key, value) for f in factors]
        hidden = [k for k in self.keys if k not in ev]
        scopes = [f.scope for f in factors]
        for var in _min_fill_order(scopes, hidden):
            bucket = [f for f in factors if var in f.scope]
            rest = [f for f in factors if var not in f.scope]
            if not bucket:
                continue
            prod = bucket[0]
            for f in bucket[1:]:
                prod = prod.multiply(f)
            factors = rest + [prod.sum_out(var)]
        result = factors[0]
        for f in factors[1:]:
            result = result.multiply(f)
        # 只保留类别维
        if result.scope != (CLASS_KEY,):
            for var in [v for v in result.scope if v != CLASS_KEY]:
                result = result.sum_out(var)
        return result

    def posterior(self, evidence: dict[str, int]) -> dict[int, float]:
        factor = self.joint(evidence)
        vals = {c: factor.table[(c,)] for c in (0, 1)}
        total = sum(vals.values())
        if total <= 0:
            return dict(self.prior)
        return {c: v / total for c, v in vals.items()}

    def predict_proba(self, X: Sequence[dict[str, int]]) -> list[float]:
        return [self.posterior(dict(row))[1] for row in X]

    def predict(self, X: Sequence[dict[str, int]], threshold: float = 0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    # ---------- 解释 ----------
    def evidence_contributions(self, evidence: dict[str, int]) -> list[dict]:
        """逐条证据计算“去掉它后后验分布的 KL 变化”，衡量该证据的影响力。"""
        base = self.posterior(evidence)
        out = []
        for key in evidence:
            reduced = {k: v for k, v in evidence.items() if k != key}
            alt = self.posterior(reduced)
            kl = sum(base[c] * math.log2(base[c] / alt[c])
                     for c in (0, 1) if base[c] > 0 and alt[c] > 0)
            out.append({"key": key, "kl": kl, "base": base, "without": alt})
        out.sort(key=lambda d: (-d["kl"], d["key"]))
        return out

    def describe(self) -> dict:
        return {
            "type": "TAN" if self.root else "NaiveBayes",
            "root": self.root,
            "nodes": len(self.keys) + 1,
            "edges": len(self.structure_edges),
            "parents": {k: list(v) for k, v in self.parents.items()},
        }