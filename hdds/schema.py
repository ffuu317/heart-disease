"""领域知识定义：Cleveland 心脏病数据的证据（特征）模式。

把原始数值按临床阈值离散化，既能让贝叶斯网络的条件概率表可解释，
也能让决策树的每个分支对应一条医生看得懂的规则。
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Optional


CLASS_KEY = "heart_disease"
CLASS_NAME = "心脏病"
CLASS_VALUES = ("无心脏病", "有心脏病")


@dataclass(frozen=True)
class Feature:
    key: str
    name: str
    kind: str                      # "continuous" | "categorical"
    labels: tuple[str, ...]
    thresholds: tuple[float, ...] = ()
    raw_map: tuple[tuple[int, int], ...] = ()   # 原始编码 -> 内部编码
    description: str = ""

    @property
    def size(self) -> int:
        return len(self.labels)

    def encode(self, raw: Optional[float]) -> Optional[int]:
        if raw is None:
            return None
        if self.kind == "continuous":
            return bisect_right(self.thresholds, float(raw))
        mapping = dict(self.raw_map)
        code = mapping.get(int(round(float(raw))))
        if code is None:
            raise ValueError(f"{self.key}: 未知原始取值 {raw!r}")
        return code

    def label(self, code: int) -> str:
        return self.labels[code]

    def split_label(self, code: int) -> str:
        """决策树切分点的人类可读标签：连续特征用阈值，类别特征用类别名。"""
        if self.kind == "continuous" and 0 <= code < len(self.thresholds):
            return f"{self.thresholds[code]:g}"
        return self.label(code)


FEATURES: tuple[Feature, ...] = (
    Feature(
        "age", "年龄", "continuous", ("<45", "45–54", "55–64", "≥65"),
        thresholds=(45, 55, 65),
        description="年龄分段，老年人群冠心病风险更高",
    ),
    Feature(
        "sex", "性别", "categorical", ("女", "男"),
        raw_map=((0, 0), (1, 1)),
        description="男性冠心病风险高于女性",
    ),
    Feature(
        "cp", "胸痛类型", "categorical",
        ("典型心绞痛", "非典型心绞痛", "非心绞痛性胸痛", "无症状"),
        raw_map=((1, 0), (2, 1), (3, 2), (4, 3)),
        description="典型心绞痛提示心肌缺血；无症状型在数据中反而常见于确诊患者",
    ),
    Feature(
        "trestbps", "静息血压", "continuous", ("<120", "120–139", "≥140"),
        thresholds=(120, 140),
        description="静息收缩压（mmHg）",
    ),
    Feature(
        "chol", "胆固醇", "continuous", ("<200", "200–239", "≥240"),
        thresholds=(200, 240),
        description="血清胆固醇（mg/dL）",
    ),
    Feature(
        "fbs", "空腹血糖", "categorical", ("正常", "偏高"),
        raw_map=((0, 0), (1, 1)),
        description="空腹血糖是否 >120 mg/dL",
    ),
    Feature(
        "restecg", "静息心电图", "categorical", ("正常", "ST-T 异常", "左室肥厚"),
        raw_map=((0, 0), (1, 1), (2, 2)),
        description="静息心电图结果",
    ),
    Feature(
        "thalach", "最大心率", "continuous", ("<120", "120–149", "≥150"),
        thresholds=(120, 150),
        description="运动试验达到的最大心率（bpm）",
    ),
    Feature(
        "exang", "运动诱发心绞痛", "categorical", ("否", "是"),
        raw_map=((0, 0), (1, 1)),
        description="运动是否诱发心绞痛",
    ),
    Feature(
        "oldpeak", "ST 段压低", "continuous", ("<0.5", "0.5–1.5", "≥1.5"),
        thresholds=(0.5, 1.5),
        description="运动相对于静息的 ST 段压低幅度（mm）",
    ),
    Feature(
        "slope", "ST 段斜率", "categorical", ("上斜", "平坦", "下斜"),
        raw_map=((1, 0), (2, 1), (3, 2)),
        description="运动高峰时 ST 段斜率",
    ),
    Feature(
        "ca", "狭窄血管数", "categorical", ("0 支", "1 支", "2 支", "3 支"),
        raw_map=((0, 0), (1, 1), (2, 2), (3, 3)),
        description="荧光透视可见的狭窄血管数量",
    ),
    Feature(
        "thal", "地中海贫血/灌注", "categorical", ("正常", "固定缺损", "可逆缺损"),
        raw_map=((3, 0), (6, 1), (7, 2)),
        description="地中海贫血/心肌灌注扫描结果",
    ),
)

FEATURE_BY_KEY = {f.key: f for f in FEATURES}
FEATURE_KEYS = tuple(f.key for f in FEATURES)
DOMAINS = {f.key: f.size for f in FEATURES}
DOMAINS[CLASS_KEY] = len(CLASS_VALUES)
VALUE_LABELS = {f.key: f.labels for f in FEATURES}
VALUE_LABELS[CLASS_KEY] = CLASS_VALUES


def feature_name(key: str) -> str:
    if key == CLASS_KEY:
        return CLASS_NAME
    return FEATURE_BY_KEY[key].name


def value_label(key: str, code: int) -> str:
    return VALUE_LABELS[key][code]