"""用 Pillow 绘制报告所需图表（ROC、混淆矩阵、网络结构、特征重要性）。

只依赖 Pillow，避免引入 matplotlib。
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT_REG = Path("C:/Windows/Fonts/msyh.ttc")
FONT_BOLD = Path("C:/Windows/Fonts/msyhbd.ttc")
FONT_MONO = Path("C:/Windows/Fonts/consola.ttf")

INK = (32, 41, 56)
MUTED = (110, 122, 140)
GRID = (226, 232, 240)
BLUE = (37, 99, 235)
ORANGE = (234, 88, 12)
GREEN = (5, 150, 105)
RED = (190, 40, 40)


def font(size: int, bold: bool = False):
    path = FONT_BOLD if bold else FONT_REG
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


def _text(draw: ImageDraw.ImageDraw, xy, text: str, size: int = 20,
          color=INK, bold: bool = False, anchor: str = "la"):
    draw.text(xy, text, font=font(size, bold), fill=color, anchor=anchor)


def roc_chart(path: Path, series: dict[str, tuple[list[tuple[float, float]], float]]):
    W, H = 1200, 900
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    left, top, right, bottom = 110, 100, W - 60, 690
    pw, ph = right - left, bottom - top

    for i in range(6):
        x = left + pw * i / 5
        y = bottom - ph * i / 5
        d.line([(x, top), (x, bottom)], fill=GRID, width=1)
        d.line([(left, y), (right, y)], fill=GRID, width=1)
        _text(d, (x, bottom + 12), f"{i / 5:.1f}", 18, MUTED, anchor="ma")
        _text(d, (left - 14, y), f"{i / 5:.1f}", 18, MUTED, anchor="rm")

    d.line([(left, top), (left, bottom)], fill=INK, width=2)
    d.line([(left, bottom), (right, bottom)], fill=INK, width=2)
    d.line([(left, bottom), (right, top)], fill=(170, 180, 195), width=2)
    _text(d, ((left + right) / 2, bottom + 42), "假阳性率 FPR", 22, INK, anchor="ma")
    _text(d, (left, 56), "真阳性率 TPR", 22, INK, anchor="la")
    _text(d, (W / 2, 22), "ROC 曲线：三种诊断模型（测试集 91 例）", 28, INK, True, "ma")

    colors = [BLUE, ORANGE, GREEN]
    for idx, (name, (points, auc)) in enumerate(series.items()):
        xy = [(left + fpr * pw, bottom - tpr * ph) for fpr, tpr in points]
        if len(xy) > 1:
            d.line(xy, fill=colors[idx % len(colors)], width=4)

    # 图例放在坐标区下方的空白带，避免遮挡曲线
    legend_y = 772
    d.rounded_rectangle([left - 4, legend_y - 14, right + 4, legend_y + 62],
                        radius=10, fill=(248, 250, 252), outline=(226, 232, 240))
    for idx, (name, (points, auc)) in enumerate(series.items()):
        lx = left + 18 + idx * 356
        d.line([(lx, legend_y + 12), (lx + 34, legend_y + 12)],
               fill=colors[idx % len(colors)], width=6)
        _text(d, (lx + 46, legend_y), f"{name}  AUC = {auc:.3f}", 20, INK)

    img.save(path, "PNG")


def confusion_chart(path: Path, cm: dict[str, int], title: str):
    W, H = 620, 560
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    left, top, cell = 150, 120, 180
    total = sum(cm.values()) or 1
    cells = [[("TN", cm["TN"], 0, 0), ("FP", cm["FP"], 0, 1)],
             [("FN", cm["FN"], 1, 0), ("TP", cm["TP"], 1, 1)]]
    max_v = max(cm.values()) or 1
    for row in cells:
        for name, v, r, c in row:
            x0, y0 = left + c * cell, top + r * cell
            correct = name in ("TN", "TP")
            color = (219, 234, 254) if correct else (254, 226, 226)
            d.rectangle([x0, y0, x0 + cell, y0 + cell], fill=color, outline="white", width=4)
            _text(d, (x0 + cell / 2, y0 + 42), name, 22, MUTED, True, "ma")
            _text(d, (x0 + cell / 2, y0 + 92), str(v), 54, INK, True, "ma")
            _text(d, (x0 + cell / 2, y0 + 150), f"{v / total:.0%}", 18, MUTED, False, "ma")
    _text(d, (left + cell, top - 34), "预测：无心脏病", 18, INK, False, "ma")
    _text(d, (left + 2 * cell, top - 34), "预测：有心脏病", 18, INK, False, "ma")
    _text(d, (left - 16, top + cell / 2), "真实\n无病", 18, INK, False, "rm")
    _text(d, (left - 16, top + 1.5 * cell), "真实\n有病", 18, INK, False, "rm")
    _text(d, (W / 2, 40), title, 26, INK, True, "ma")
    _text(d, (W / 2, H - 34), f"测试集样本 {total} 例", 16, MUTED, False, "ma")
    img.save(path, "PNG")


def network_chart(path: Path, parents: dict[str, list[str]], root: str,
                  features, title: str = "TAN 贝叶斯网络结构"):
    """横向绘制 TAN 的特征树：根在左，叶子在右。

    类别节点到 13 个特征的边在图中省略，仅以顶部说明标注；横向布局能让
    8 个叶节点各占一行，避免纵向布局把文字压得过小。
    """
    W, H = 1780, 1400
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    _text(d, (W / 2, 26), title, 46, INK, True, "ma")
    _text(d, (W / 2, 86), "14 个节点、25 条边；橙色为特征间依赖（Chow-Liu 最大生成树）",
          26, MUTED, False, "ma")

    names = {f.key: f.name for f in features}
    keys = [f.key for f in features]
    children: dict[str, list[str]] = {k: [] for k in keys}
    for key in keys:
        for p in parents[key]:
            if p != "heart_disease":
                children[p].append(key)
    for k in children:
        children[k].sort(key=keys.index)

    bw, bh, col_gap, row_gap = 300, 120, 40, 28
    left, top = 50, 176
    pos: dict[str, tuple[float, float]] = {}
    leaf_rows: list[float] = []

    def place(node: str, depth: int) -> float:
        kids = children.get(node, [])
        if not kids:
            y = top + len(leaf_rows) * (bh + row_gap)
            leaf_rows.append(y)
        else:
            ys = [place(kid, depth + 1) for kid in kids]
            y = (ys[0] + ys[-1]) / 2
        pos[node] = (left + depth * (bw + col_gap), y)
        return y

    place(root, 0)

    # 树边：从父节点右缘指向子节点左缘
    for key in keys:
        for p in parents[key]:
            if p == "heart_disease" or p not in pos or key not in pos:
                continue
            x1, y1 = pos[p]
            x2, y2 = pos[key]
            sx, sy = x1 + bw, y1 + bh / 2
            ex, ey = x2, y2 + bh / 2
            d.line([(sx, sy), (ex - 10, ey)], fill=ORANGE, width=4)
            d.polygon([(ex, ey), (ex - 14, ey - 8), (ex - 14, ey + 8)], fill=ORANGE)

    # 节点
    for key in keys:
        x, y = pos[key]
        is_root = key == root
        fill = (255, 247, 237) if is_root else (248, 250, 252)
        outline = ORANGE if is_root else (203, 213, 225)
        d.rounded_rectangle([x, y, x + bw, y + bh], radius=12,
                            fill=fill, outline=outline, width=4 if is_root else 2)
        _text(d, (x + 14, y + 14), names[key], 38, INK, True)
        _text(d, (x + 14, y + 70), f"{key} · 父节点 {parent_count(parents, key)}",
              24, MUTED)
        if is_root:
            _text(d, (x + bw - 14, y + 70), "根", 24, ORANGE, True, "ra")

    # 顶部说明
    note_y = 112
    d.rounded_rectangle([W / 2 - 620, note_y, W / 2 + 620, note_y + 52], radius=10,
                        fill=(239, 246, 255), outline=(191, 219, 254))
    d.ellipse([W / 2 - 596, note_y + 20, W / 2 - 584, note_y + 32], fill=(30, 64, 175))
    _text(d, (W / 2 - 572, note_y + 14),
          "类别节点 heart_disease 以有向边连接全部 13 个特征（13 条边，图中省略）",
          28, (30, 64, 175))
    img.save(path, "PNG")


def parent_count(parents: dict[str, list[str]], key: str) -> int:
    return len(parents.get(key, []))


def importance_chart(path: Path, items: Sequence[tuple[str, float]], names: dict[str, str]):
    items = list(items)[:8]
    W, H = 1000, 560
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    _text(d, (W / 2, 34), "决策树特征重要性（加权信息增益率）", 26, INK, True, "ma")
    left, top = 260, 100
    bar_w = W - left - 120
    max_v = max((v for _, v in items), default=1)
    for i, (key, value) in enumerate(items):
        y = top + i * 52
        w = int(bar_w * value / max_v) if max_v else 0
        d.rounded_rectangle([left, y, left + w, y + 30], radius=6, fill=BLUE)
        _text(d, (left - 12, y + 4), names.get(key, key), 17, INK, False, "ra")
        _text(d, (left + w + 10, y + 5), f"{value:.1%}", 15, MUTED)
    img.save(path, "PNG")