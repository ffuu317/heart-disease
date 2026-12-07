"""数据读取、离散化、分层划分与缺失值处理。"""
from __future__ import annotations

import csv
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from .schema import CLASS_KEY, FEATURES, FEATURE_KEYS, FEATURE_BY_KEY

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "processed.cleveland.data"
RAW_COLUMNS = ("age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
               "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num")


@dataclass
class Dataset:
    X: list[dict[str, int]]
    y: list[int]
    train_idx: list[int]
    test_idx: list[int]
    folds: list[tuple[list[int], list[int]]]
    missing_filled: dict[str, int] = field(default_factory=dict)
    source: str = ""
    raw_rows: list[dict[str, Optional[float]]] = field(default_factory=list)

    def subset(self, idx: Iterable[int]) -> tuple[list[dict[str, int]], list[int]]:
        idx = list(idx)
        return [self.X[i] for i in idx], [self.y[i] for i in idx]

    @property
    def train(self):
        return self.subset(self.train_idx)

    @property
    def test(self):
        return self.subset(self.test_idx)

    def stats(self) -> dict:
        counts = Counter(self.y)
        return {
            "样本数": len(self.y),
            "患病": counts.get(1, 0),
            "无病": counts.get(0, 0),
            "患病率": round(counts.get(1, 0) / max(len(self.y), 1), 4),
            "训练集": len(self.train_idx),
            "测试集": len(self.test_idx),
            "缺失填补": dict(self.missing_filled),
            "数据来源": self.source,
        }


def load_raw(path: str | Path = DEFAULT_DATA) -> list[dict[str, Optional[float]]]:
    """读取 Cleveland 原始文件（无表头，缺失值记为 ?）。"""
    path = Path(path)
    rows: list[dict[str, Optional[float]]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, row in enumerate(csv.reader(fh), 1):
            if not row or all(not c.strip() for c in row):
                continue
            if len(row) != len(RAW_COLUMNS):
                raise ValueError(f"{path}:{line_no} 列数应为 {len(RAW_COLUMNS)}，实际 {len(row)}")
            rec: dict[str, Optional[float]] = {}
            for key, cell in zip(RAW_COLUMNS, row):
                cell = cell.strip()
                rec[key] = None if cell in ("?", "") else float(cell)
            rows.append(rec)
    return rows


def stratified_split(y: list[int], test_size: float = 0.3,
                     seed: int = 42) -> tuple[list[int], list[int]]:
    """按类别分层抽样，返回 (train_idx, test_idx)。"""
    rng = random.Random(seed)
    train: list[int] = []
    test: list[int] = []
    for cls in sorted(set(y)):
        idx = [i for i, v in enumerate(y) if v == cls]
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_size))
        test.extend(idx[:n_test])
        train.extend(idx[n_test:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def stratified_folds(y: list[int], k: int = 5, seed: int = 42) -> list[tuple[list[int], list[int]]]:
    """分层 K 折，返回每折的 (train_idx, test_idx)。"""
    rng = random.Random(seed)
    assignment: list[int] = [0] * len(y)
    for cls in sorted(set(y)):
        idx = [i for i, v in enumerate(y) if v == cls]
        rng.shuffle(idx)
        for pos, i in enumerate(idx):
            assignment[i] = pos % k
    folds = []
    for f in range(k):
        test = [i for i, a in enumerate(assignment) if a == f]
        train = [i for i, a in enumerate(assignment) if a != f]
        folds.append((train, test))
    return folds


def _encode_rows(rows: list[dict[str, Optional[float]]]) -> tuple[list[dict[str, int | None]], list[int]]:
    X: list[dict[str, int | None]] = []
    y: list[int] = []
    for rec in rows:
        item: dict[str, int | None] = {}
        for feat in FEATURES:
            item[feat.key] = feat.encode(rec.get(feat.key))
        X.append(item)
        y.append(1 if (rec.get("num") or 0) > 0 else 0)
    return X, y


def prepare(path: str | Path = DEFAULT_DATA, test_size: float = 0.3,
            seed: int = 42, folds: int = 5) -> Dataset:
    """完整预处理流程：编码 -> 分层划分 -> 仅用训练集众数填补缺失。"""
    path = Path(path)
    raw = load_raw(path)
    X, y = _encode_rows(raw)
    train_idx, test_idx = stratified_split(y, test_size=test_size, seed=seed)

    missing_filled: dict[str, int] = {}
    for key in FEATURE_KEYS:
        values = [X[i][key] for i in train_idx if X[i][key] is not None]
        if not values:
            raise ValueError(f"特征 {key} 在训练集中没有可用取值")
        counts = Counter(values)
        mode = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        filled = 0
        for row in X:
            if row[key] is None:
                row[key] = mode
                filled += 1
        if filled:
            missing_filled[key] = filled

    clean: list[dict[str, int]] = []
    for row in X:
        clean.append({k: int(v) for k, v in row.items() if v is not None})

    return Dataset(
        X=clean,
        y=y,
        train_idx=train_idx,
        test_idx=test_idx,
        folds=stratified_folds(y, folds, seed),
        missing_filled=missing_filled,
        source=str(path),
        raw_rows=raw,
    )


def class_counts(y: Iterable[int]) -> dict[int, int]:
    return dict(Counter(y))