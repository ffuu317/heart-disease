# 基于贝叶斯网络与决策树的心脏病诊断系统

课程实验：知识表达与推理。项目**不依赖任何第三方库**，从零实现 TAN 贝叶斯网络（互信息构树、Laplace 参数学习、变量消元精确推理）与 C4.5 风格决策树（信息增益率、连续阈值二分、验证集 REP 剪枝），并提供命令行交互诊断和 Web Playground。

> 医学免责声明：本项目为课程实验，输出仅为模型推断，不能替代医生诊断。

## 1. 实验要求对应

| 实验要求 | 本项目对应 |
| --- | --- |
| 阅读知识表达与推理教程，理解核心机制 | `hdds/bn.py`、`hdds/tree.py` 内附中文注释，逐行实现结构与推理 |
| 玩转 playground 交互界面 | `python main.py serve`，浏览器交互诊断（含证据影响力解释） |
| 从零搭建贝叶斯网络/决策树疾病诊断系统 | 纯 Python 实现两套模型，无 sklearn / pgmpy |
| 数据集 ddrplus.js / 完整 ddrplus | 见下文“数据说明”（离线环境使用课程压缩包自带 Cleveland 数据） |
| GitHub repo | `git init` 后按第 7 节推送，报告中的链接需替换为实际地址 |
| 报告含 repo 链接、运行截图、总结与心得 | `心脏病诊断实验报告.docx`（由项目根目录生成） |

## 2. 数据集

- 文件：`data/processed.cleveland.data`（303 例、13 个特征、1 个标签，UCI Heart Disease Cleveland）。
- 标签：原始 `num` 0 表示无心脏病，1–4 表示有心脏病（二分类）。
- 缺失：`ca` 4 处、`thal` 2 处，**只用训练集众数**填补，避免测试集信息泄漏。
- 划分：按类别分层 7:3，`seed=42`，得到训练 212 例、测试 91 例；另做分层 5 折交叉验证。
- 离散化：年龄、血压、胆固醇、最大心率、ST 段压低按临床阈值分箱；胸痛类型、心电图、斜率、thal 按原始类别编码。全部映射见 `hdds/schema.py`。

**为什么不是 DDXPlus？** 本实验环境完全离线，`ddrplus.js` 与完整 DDXPlus 数据集体积大且无法从网络获取，因此使用课程压缩包自带的 Cleveland 数据，保证任何人 clone 后可直接复现。若课程强制要求 DDXPlus，只需替换 `hdds/data.py` 的读取与 `hdds/schema.py` 的特征定义，BN/DT/推理/指标代码无需改动。

## 3. 快速开始

要求 Python 3.9+，无第三方依赖。

```bash
# 完整实验：训练、评估、交叉验证、生成图表
python main.py run

# 完整实验 + 一个测试病例的推理演示
python main.py demo

# 交互式问诊（逐项输入，回车采用默认档）
python main.py diagnose

# Web Playground（默认 http://127.0.0.1:8765）
python main.py serve --port 8765
```

运行后在 `results/` 生成：

- `metrics.json` / `metrics.csv`：三个模型在测试集上的全部指标
- `cv.csv`：5 折交叉验证结果
- `roc.png`、`cm_tan.png`、`cm_dt.png`、`structure.png`、`importance.png`
- `screenshot_console.png`、`screenshot_web.png`：项目运行截图

## 4. 方法

### 4.1 TAN 贝叶斯网络

1. 计算每个特征与类别、特征与特征之间的互信息；
2. 以特征为节点，按互信息从大到小做 Kruskal 最大生成树（Chow–Liu 树）；
3. 选择与类别互信息最大的特征为根，BFS 定向，得到每个特征至多一个特征父节点；
4. 每个节点以“类别 + 特征父节点”为条件，用 Laplace 平滑（α=1）估计 CPT；
5. 推理时把 CPT 展开为因子，按最小填充启发式选择消元顺序，做变量消元得到精确后验 `P(心脏病 | 证据)`；
6. 证据影响力：逐项去掉证据，计算后验分布的 KL 变化，作为“该指标对本次判断的影响”。

学到的结构：根节点为 `ca`（狭窄血管数），共 25 条边、88 项 CPT。

### 4.2 C4.5 风格决策树

- 每个内部节点在某个有序特征上做 `value <= cut` 的二分；
- 以**信息增益率**（增益 / 划分熵）选择切分，限制最大深度 12、叶最少 6 例；
- 用训练集内部的验证子集做自底向上 REP 剪枝；
- 输出 IF–THEN 规则，作为与贝叶斯网络互补的白盒解释。

最终树：33 个节点、17 个叶、深度 6。

## 5. 实验结果（测试集 91 例）

| 模型 | Accuracy | Precision | Recall | Specificity | F1 | AUC |
| --- | --- | --- | --- | --- | --- | --- |
| TAN 贝叶斯网络 | **0.879** | 0.897 | 0.833 | 0.918 | **0.864** | 0.907 |
| 朴素贝叶斯（对照） | 0.868 | 0.875 | 0.833 | 0.898 | 0.854 | **0.931** |
| C4.5 决策树 | 0.857 | 0.854 | 0.833 | 0.878 | 0.843 | 0.867 |

- TAN 的 Accuracy 95% bootstrap 置信区间：[0.813, 0.934]；AUC 置信区间：[0.838, 0.961]。
- 分层 5 折交叉验证：TAN 0.822 ± 0.041（AUC 0.900）；朴素贝叶斯 0.838 ± 0.044（AUC 0.904）；决策树 0.779 ± 0.052（AUC 0.868）。
- 解读：测试集上 TAN 最好，但交叉验证中朴素贝叶斯略高，差距约在一个标准差内；说明 303 例小样本下结构学习存在方差，报告不宣称某模型“显著更优”。

## 6. 项目结构

```
heart-disease-bn-dt/
├─ main.py                 # CLI：run / demo / diagnose / serve
├─ hdds/
│  ├─ schema.py            # 13 个特征、临床分箱、标签映射
│  ├─ data.py              # 读取、编码、分层划分、缺失填补
│  ├─ bn.py                # TAN 结构学习、CPT、变量消元推理
│  ├─ tree.py              # C4.5 决策树、REP 剪枝、规则导出
│  ├─ metrics.py           # 混淆矩阵、P/R/F1、AUC、bootstrap
│  ├─ figures.py           # Pillow 绘制 ROC/混淆矩阵/结构图/重要性
│  └─ web.py               # 标准库 HTTP 服务 + 内嵌 Playground
├─ data/processed.cleveland.data
├─ results/                # 指标、图表、运行截图
└─ tests/test_core.py      # 算法单元测试
```

## 7. 推送到 GitHub

仓库尚未创建。创建空仓库后执行：

```bash
git init
git add .
git commit -m "feat: TAN Bayesian network and C4.5 decision tree for heart disease diagnosis"
git branch -M main
git remote add origin https://github.com/<你的用户名>/heart-disease-bn-dt.git
git push -u origin main
```

推送后把实验报告封面中的 `REPO_URL` 占位符替换为真实仓库地址（见第 8 节）。

## 8. 报告

`心脏病诊断实验报告.docx` 包含：任务与要求、数据与方法、核心代码说明、实验结果与图表、Web/CLI 运行截图、局限与心得。文中的仓库链接目前是占位符，替换后即可提交。

## 9. 测试

```bash
python -m unittest discover -s tests -v
```

覆盖：分层划分可复现、5 折不重叠、真实数据形状、混淆矩阵与 AUC、CPT 归一化、变量消元与暴力枚举一致、决策树学习与规则导出。

## 10. 局限

- 样本仅 303 例，且来自单一医院，交叉验证方差较大；
- 特征被离散化，损失了部分连续信息；
- TAN 的结构只允许每个特征有一个特征父节点，表达能力有限；
- 未做概率校准，输出的“概率”应理解为相对风险而非临床概率。