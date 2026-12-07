"""心脏病诊断系统入口：训练、评估、图表、交互诊断与 Web playground。

用法：
    python main.py               # 完整实验（训练 + 评估 + 图表 + 示例）
    python main.py demo          # 只跑一个示例病例
    python main.py diagnose      # 交互式问诊
    python main.py serve         # 启动网页 playground（默认 8765 端口）
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

from hdds.bn import BayesianNetwork, naive_bayes_structure, tan_structure
from hdds.data import Dataset, prepare
from hdds.figures import confusion_chart, importance_chart, network_chart, roc_chart
from hdds.metrics import auc, bootstrap_ci, roc_points, summarize
from hdds.schema import (CLASS_KEY, CLASS_VALUES, FEATURE_BY_KEY, FEATURE_KEYS,
                        FEATURES, feature_name, value_label)
from hdds.tree import DecisionTree

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

MODEL_NAMES = {
    "tan": "TAN 贝叶斯网络",
    "nb": "朴素贝叶斯",
    "dt": "C4.5 决策树",
}


def banner(text: str) -> None:
    print("\n" + "=" * 64)
    print(text)
    print("=" * 64)


def build_models(ds: Dataset):
    Xtr, ytr = ds.train
    parents, edges, root, class_mi = tan_structure(Xtr, ytr)
    tan = BayesianNetwork(parents=parents, alpha=1.0).fit(Xtr, ytr)
    tan.root = root
    tan.mi_edges = [(a, b, round(class_mi.get(a, 0.0), 4)) for a, b in edges]
    tan.class_mi = class_mi

    nb = BayesianNetwork(parents=naive_bayes_structure(), alpha=1.0).fit(Xtr, ytr)
    nb.root = None

    dt = DecisionTree(max_depth=6, min_samples_leaf=6, alpha=0.5).fit(Xtr, ytr)
    return {"tan": tan, "nb": nb, "dt": dt}


def predict_all(models, X):
    return {
        "tan": models["tan"].predict_proba(X),
        "nb": models["nb"].predict_proba(X),
        "dt": models["dt"].predict_proba(X),
    }


def cross_validate(ds: Dataset, alpha: float = 1.0) -> dict:
    scores = {m: {"accuracy": [], "auc": []} for m in MODEL_NAMES}
    for fold_no, (tr, te) in enumerate(ds.folds, 1):
        Xtr, ytr = ds.subset(tr)
        Xte, yte = ds.subset(te)
        parents, _, root, _ = tan_structure(Xtr, ytr)
        tan = BayesianNetwork(parents=parents, alpha=alpha).fit(Xtr, ytr)
        nb = BayesianNetwork(parents=naive_bayes_structure(), alpha=alpha).fit(Xtr, ytr)
        dt = DecisionTree(max_depth=6, min_samples_leaf=6, alpha=alpha).fit(Xtr, ytr)
        for key, model in (("tan", tan), ("nb", nb), ("dt", dt)):
            probs = model.predict_proba(Xte)
            pred = [1 if p >= 0.5 else 0 for p in probs]
            scores[key]["accuracy"].append(sum(int(a == b) for a, b in zip(yte, pred)) / len(yte))
            scores[key]["auc"].append(auc(yte, probs))
    out = {}
    for key, s in scores.items():
        n = len(s["accuracy"])
        mean_acc = sum(s["accuracy"]) / n
        std_acc = math.sqrt(sum((v - mean_acc) ** 2 for v in s["accuracy"]) / n)
        mean_auc = sum(s["auc"]) / n
        out[key] = {"folds": s, "mean_accuracy": mean_acc, "std_accuracy": std_acc,
                    "mean_auc": mean_auc}
    return out


def bootstrap_auc_ci(y, scores, n_boot: int = 1000, seed: int = 42):
    rng = random.Random(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(auc([y[i] for i in idx], [scores[i] for i in idx]))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def run_experiment(verbose: bool = True):
    RESULTS.mkdir(exist_ok=True)
    ds = prepare()
    stats = ds.stats()

    banner("心脏病诊断系统 · 贝叶斯网络 + 决策树（从零实现）")
    print(f"数据集：UCI Cleveland Heart Disease，共 {stats['样本数']} 例、{len(FEATURE_KEYS)} 项证据")
    print(f"标签：无心脏病 {stats['无病']} 例 / 有心脏病 {stats['患病']} 例；"
          f"训练 {stats['训练集']} / 测试 {stats['测试集']}（分层 7:3，seed=42）")
    if stats["缺失填补"]:
        print("缺失值：仅用训练集众数填补 " + "，".join(f"{k}={v}" for k, v in stats["缺失填补"].items()))

    models = build_models(ds)
    tan, nb, dt = models["tan"], models["nb"], models["dt"]
    print(f"\n[结构学习] TAN：节点 14，边 {len(tan.structure_edges)}；"
          f"根节点 {feature_name(tan.root)}")
    top_feats = sorted(tan.class_mi.items(), key=lambda kv: -kv[1])[:3]
    print("  与类别互信息最强的证据：" +
          "；".join(f"{feature_name(k)}（{v:.3f} bit）" for k, v in top_feats))
    print(f"[参数学习] 拉普拉斯平滑 α=1.0；TAN 条件概率表 {sum(len(t) for t in tan.cpts.values())} 项")
    print(f"[剪枝策略] 决策树深度上限 6、叶最小样本 6；节点 {dt.describe()['nodes']}、"
          f"叶 {dt.describe()['leaves']}")

    print("\n[交叉验证] 5 折分层交叉验证（每折重新学习结构，避免泄漏）…")
    cv = cross_validate(ds)
    print(f"  {'方法':<16}{'CV 准确率':<18}{'CV AUC':<10}")
    for key, name in MODEL_NAMES.items():
        c = cv[key]
        print(f"  {name:<14}{c['mean_accuracy']:.3f} ± {c['std_accuracy']:.3f}      {c['mean_auc']:.3f}")

    Xte, yte = ds.test
    probs = predict_all(models, Xte)
    test = {key: summarize(yte, probs[key]) for key in MODEL_NAMES}
    print("\n[测试集] 91 例上的表现：")
    print(f"  {'方法':<16}{'准确率':<8}{'精确率':<8}{'召回率':<8}{'特异度':<8}{'F1':<8}{'AUC':<8}")
    for key, name in MODEL_NAMES.items():
        m = test[key]
        print(f"  {name:<14}{m['accuracy']:<8.3f}{m['precision']:<8.3f}{m['recall']:<8.3f}"
              f"{m['specificity']:<8.3f}{m['f1']:<8.3f}{m['auc']:<8.3f}")
    ci_acc = bootstrap_ci(yte, [1 if p >= 0.5 else 0 for p in probs["tan"]])
    ci_auc = bootstrap_auc_ci(yte, probs["tan"])
    print(f"  TAN 95% 置信区间：准确率 [{ci_acc[0]:.3f}, {ci_acc[1]:.3f}]，"
          f"AUC [{ci_auc[0]:.3f}, {ci_auc[1]:.3f}]")

    # ---------- 图表 ----------
    roc_series = {name: (roc_points(yte, probs[key]), test[key]["auc"])
                  for key, name in MODEL_NAMES.items()}
    roc_chart(RESULTS / "roc.png", roc_series)
    confusion_chart(RESULTS / "cm_tan.png", {k: test["tan"][k] for k in ("TP", "FP", "TN", "FN")},
                    "TAN 贝叶斯网络 · 混淆矩阵")
    confusion_chart(RESULTS / "cm_dt.png", {k: test["dt"][k] for k in ("TP", "FP", "TN", "FN")},
                    "C4.5 决策树 · 混淆矩阵")
    network_chart(RESULTS / "structure.png", tan.parents, tan.root, FEATURES)
    importance_chart(RESULTS / "importance.png", dt.importance(),
                     {f.key: f.name for f in FEATURES})

    # ---------- 保存 ----------
    payload = {
        "dataset": stats,
        "structure": {
            "root": tan.root,
            "edges": [{"parent": p, "child": c} for p, c in tan.structure_edges],
            "class_mi": {k: round(v, 4) for k, v in tan.class_mi.items()},
        },
        "hyperparameters": {"alpha": 1.0, "max_depth": 6, "min_samples_leaf": 6},
        "test": {MODEL_NAMES[k]: v for k, v in test.items()},
        "ci": {"accuracy": ci_acc, "auc": ci_auc},
        "cv": {MODEL_NAMES[k]: {"folds": cv[k]["folds"],
                                 "mean_accuracy": cv[k]["mean_accuracy"],
                                 "std_accuracy": cv[k]["std_accuracy"],
                                 "mean_auc": cv[k]["mean_auc"]} for k in MODEL_NAMES},
        "tree": dt.describe(),
        "tree_rules": dt.rules(),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                          encoding="utf-8")

    with (RESULTS / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["方法", "准确率", "精确率", "召回率", "特异度", "F1", "AUC",
                    "TP", "FP", "TN", "FN"])
        for key, name in MODEL_NAMES.items():
            m = test[key]
            w.writerow([name] + [round(m[x], 3) for x in ("accuracy", "precision", "recall",
                                                          "specificity", "f1", "auc")]
                       + [m[x] for x in ("TP", "FP", "TN", "FN")])
    with (RESULTS / "cv.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["方法", "折1", "折2", "折3", "折4", "折5", "均值", "标准差"])
        for key, name in MODEL_NAMES.items():
            folds = [round(v, 4) for v in cv[key]["folds"]["accuracy"]]
            w.writerow([name] + folds + [round(cv[key]["mean_accuracy"], 4),
                                          round(cv[key]["std_accuracy"], 4)])

    print("\n[输出] results/metrics.json、metrics.csv、cv.csv、roc.png、cm_tan.png、"
          "cm_dt.png、structure.png、importance.png")
    return {"ds": ds, "models": models, "stats": stats, "test": test, "cv": cv,
            "ci": ci_acc, "ci_auc": ci_auc, "probs": probs}


def raw_feature_text(row: dict, key: str) -> str:
    raw = row.get(key)
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return "未记录"
    feat = FEATURE_BY_KEY[key]
    return feat.label(feat.encode(raw))


def demo_case(ds: Dataset, models, sample_idx: int | None = None):
    """挑一个测试集病例做“真实运行”展示，并给出证据解释。"""
    Xte, yte = ds.test
    tan = models["tan"]
    if sample_idx is None:
        posts = [tan.posterior(dict(row))[1] for row in Xte]
        sample_idx = min(range(len(Xte)), key=lambda i: abs(posts[i] - 0.5))
    row = Xte[sample_idx]
    raw = ds.raw_rows[ds.test_idx[sample_idx]]
    post = tan.posterior(dict(row))
    banner("诊断示例（测试集病例）")
    items = [f"{f.name}={raw_feature_text(raw, f.key)}" for f in FEATURES]
    for i in range(0, len(items), 3):
        print("  " + " | ".join(items[i:i + 3]))
    print(f"\nTAN 后验：P(有心脏病) = {post[1]:.3f}，P(无心脏病) = {post[0]:.3f}")
    print(f"判定：{'阳性（建议进一步检查）' if post[1] >= 0.5 else '阴性（倾向低风险）'}"
          f"；真实标签：{CLASS_VALUES[yte[sample_idx]]}")
    contrib = tan.evidence_contributions(dict(row))[:4]
    print("\n证据影响力（去掉该证据后后验分布的 KL 变化，bit）：")
    for item in contrib:
        print(f"  - {feature_name(item['key'])}：KL={item['kl']:.4f}，"
              f"去掉后 P(有病)={item['without'][1]:.3f}")
    print("\n提示：以上为模型推断，不构成医学诊断；症状持续请及时就医。")


def ask_choice(feat) -> int:
    print(f"\n{feat.name}（{feat.description}）")
    for i in range(feat.size):
        print(f"  [{i}] {feat.labels[i]}")
    while True:
        try:
            raw = input(f"请选择 0-{feat.size - 1}：").strip()
        except EOFError:
            raise SystemExit("\n已退出。")
        if raw.isdigit() and 0 <= int(raw) < feat.size:
            return int(raw)
        print("输入无效，请重新输入。")


def diagnose(ds: Dataset, models):
    tan = models["tan"]
    banner("交互式问诊 · 贝叶斯网络精确推理")
    print("请根据近期检查结果逐项选择；模型会实时给出后验概率与主要证据。\n")
    while True:
        evidence = {}
        for i, feat in enumerate(FEATURES, 1):
            print(f"\n[{i}/{len(FEATURES)}]", end=" ")
            evidence[feat.key] = ask_choice(feat)
        post = tan.posterior(evidence)
        print("\n" + "-" * 64)
        print(f"P(有心脏病) = {post[1]:.3f}    P(无心脏病) = {post[0]:.3f}")
        if post[1] >= 0.7:
            print("风险分层：高 —— 建议尽快到心内科就诊，结合心电图/冠脉造影等检查。")
        elif post[1] >= 0.4:
            print("风险分层：中 —— 建议近期复查，并控制血压、血脂、血糖等危险因素。")
        else:
            print("风险分层：低 —— 保持健康生活方式，如有胸痛/气短等症状仍应及时就医。")
        print("主要证据：")
        for item in tan.evidence_contributions(evidence)[:3]:
            print(f"  - {feature_name(item['key'])}：KL={item['kl']:.4f} bit")
        print("说明：本系统仅用于课程实验，不构成医学诊断。")
        try:
            again = input("\n按 Enter 继续下一例，输入 q 退出：").strip().lower()
        except EOFError:
            break
        if again == "q":
            break


def serve(port: int = 8765):
    from hdds.web import create_server

    ds = prepare()
    models = build_models(ds)
    httpd, url = create_server(models, ds, port=port)
    print(f"网页 playground 已启动：{url}")
    print("按 Ctrl+C 停止。")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")


def main(argv=None):
    parser = argparse.ArgumentParser(description="心脏病诊断系统（贝叶斯网络 + 决策树）")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("run", help="完整实验（默认）")
    sub.add_parser("demo", help="只运行一个示例病例")
    sub.add_parser("diagnose", help="交互式问诊")
    p_serve = sub.add_parser("serve", help="启动网页 playground")
    p_serve.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        serve(args.port)
        return
    if args.cmd == "demo":
        ds = prepare()
        demo_case(ds, build_models(ds))
        return
    if args.cmd == "diagnose":
        ds = prepare()
        diagnose(ds, build_models(ds))
        return
    result = run_experiment()
    if args.cmd is None:
        demo_case(result["ds"], result["models"])


if __name__ == "__main__":
    sys.exit(main())