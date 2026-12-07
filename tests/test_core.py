"""核心算法单元测试：数据划分、指标、变量消元、决策树。

运行：python -m unittest discover -s tests -v
"""
from __future__ import annotations

import itertools
import math
import unittest

from hdds.bn import BayesianNetwork
from hdds.data import prepare, stratified_folds, stratified_split
from hdds.metrics import auc, confusion, summarize
from hdds.schema import CLASS_KEY, FEATURES, Feature
from hdds.tree import DecisionTree


class TestData(unittest.TestCase):
    def test_split_is_stratified_and_reproducible(self):
        y = [0] * 70 + [1] * 30
        a = stratified_split(y, test_size=0.3, seed=42)
        b = stratified_split(y, test_size=0.3, seed=42)
        self.assertEqual(a, b)
        train, test = a
        self.assertEqual(len(test), 30)
        self.assertEqual(sum(1 for i in test if y[i] == 1), 9)
        self.assertFalse(set(train) & set(test))
        self.assertEqual(sorted(train + test), list(range(len(y))))

    def test_folds_are_disjoint_and_cover_all(self):
        y = [i % 2 for i in range(101)]
        folds = stratified_folds(y, k=5, seed=42)
        flat = [i for train, test in folds for i in test]
        self.assertEqual(sorted(flat), list(range(len(y))))
        self.assertEqual(len(flat), len(y))

    def test_real_dataset_shape(self):
        ds = prepare()
        self.assertEqual(len(ds.y), 303)
        self.assertEqual(len(ds.train[0]), 212)
        self.assertEqual(len(ds.test[0]), 91)
        self.assertEqual(sum(ds.y), 139)


class TestMetrics(unittest.TestCase):
    def test_confusion_and_summary(self):
        y = [0, 0, 1, 1]
        p = [0, 1, 0, 1]
        cm = confusion(y, p)
        self.assertEqual((cm["TN"], cm["FP"], cm["FN"], cm["TP"]), (1, 1, 1, 1))
        s = summarize(y, [0.1, 0.8, 0.2, 0.9])
        self.assertAlmostEqual(s["accuracy"], 0.5)
        self.assertAlmostEqual(s["recall"], 0.5)
        self.assertAlmostEqual(s["specificity"], 0.5)

    def test_auc_perfect_and_reversed(self):
        y = [0, 0, 1, 1]
        self.assertAlmostEqual(auc(y, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(auc(y, [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertAlmostEqual(auc([0, 1], [0.5, 0.5]), 0.5)

    def test_auc_rank_formula(self):
        y = [0, 0, 1, 1]
        # 正类分数 0.35、0.8：0.35 赢 1 个负类，0.8 赢 2 个，共 3/4 对
        self.assertAlmostEqual(auc(y, [0.1, 0.35, 0.4, 0.8]), 1.0)
        self.assertAlmostEqual(auc(y, [0.1, 0.4, 0.35, 0.8]), 0.75)


class TestBayesianNetwork(unittest.TestCase):
    @staticmethod
    def _toy():
        features = [Feature("a", "A", "binary", ("x", "y")),
                    Feature("b", "B", "binary", ("x", "y")),
                    Feature("c", "C", "binary", ("x", "y"))]
        X, y = [], []
        for c, a, b in itertools.product((0, 1), repeat=3):
            X.append({"a": a, "b": b, "c": c})
            y.append(1 if (a + b + c) >= 2 else 0)
        bn = BayesianNetwork(features).fit(X, y)
        return features, X, bn

    def _brute_force(self, features, bn, evidence):
        keys = [f.key for f in features]
        total = {c: 0.0 for c in (0, 1)}
        free = [k for k in keys if k not in evidence]
        for c in (0, 1):
            for combo in itertools.product(*[range(2) for _ in free]):
                assign = dict(zip(free, combo))
                assign.update(evidence)
                assign[CLASS_KEY] = c
                p = bn.prior[c]
                for f in features:
                    parents = bn.parents[f.key]
                    index = tuple(assign[k] for k in parents)
                    p *= bn.cpts[f.key][index][assign[f.key]]
                total[c] += p
        z = sum(total.values())
        return {c: p / z for c, p in total.items()}

    def test_posterior_matches_enumeration(self):
        features, _, bn = self._toy()
        evidence = {"a": 1, "b": 0}
        got = bn.posterior(evidence)
        want = self._brute_force(features, bn, evidence)
        for c in (0, 1):
            self.assertAlmostEqual(got[c], want[c], places=10)

    def test_posterior_normalised(self):
        _, _, bn = self._toy()
        post = bn.posterior({})
        self.assertAlmostEqual(sum(post.values()), 1.0)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in post.values()))

    def test_cpt_sums_to_one(self):
        features, _, bn = self._toy()
        for f in features:
            parents = bn.parents[f.key]
            for combo in itertools.product(*[range(2) for _ in parents]):
                self.assertAlmostEqual(sum(bn.cpts[f.key][combo]), 1.0, places=12)


class TestDecisionTree(unittest.TestCase):
    def test_learns_simple_threshold(self):
        X, y = [], []
        for a, b in itertools.product(range(3), repeat=2):
            X.append({"a": a, "b": b})
            y.append(1 if a >= 1 else 0)
        tree = DecisionTree(min_samples_leaf=1).fit(X, y, keys=["a", "b"])
        self.assertEqual(tree.predict(X), y)
        self.assertTrue(tree.rules())
        self.assertGreaterEqual(tree.describe()["depth"], 1)

    def test_probability_range(self):
        X = [{"a": i % 3, "b": (i // 3) % 2} for i in range(40)]
        y = [1 if x["a"] == 2 else 0 for x in X]
        tree = DecisionTree(min_samples_leaf=2).fit(X, y, keys=["a", "b"])
        probs = tree.predict_proba(X)
        self.assertTrue(all(0.0 < p < 1.0 for p in probs))
        self.assertEqual(tree.predict(X), y)


class TestHandCraftedJoint(unittest.TestCase):
    def test_single_feature_posterior(self):
        f = Feature("x", "X", "binary", ("no", "yes"))
        X = [{"x": 0}] * 60 + [{"x": 1}] * 40
        y = [0] * 50 + [1] * 10 + [0] * 10 + [1] * 30
        bn = BayesianNetwork([f]).fit(X, y)
        # P(x=1|y=1)=(30+1)/(40+2)，P(x=1|y=0)=(10+1)/(60+2)，先验 P(y=1)=40/100
        p1 = bn.prior[1] * 31 / 42
        p0 = bn.prior[0] * 11 / 62
        self.assertAlmostEqual(bn.posterior({"x": 1})[1], p1 / (p0 + p1))


if __name__ == "__main__":
    unittest.main(verbosity=2)