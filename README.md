# 论文问答系统 · 候选答案排序与复核策略

[评测结果](results/summary.json)　[证据检索示例](demo.py)　[复核队列](audit.py)　[分组训练](train.py)

**排序器能选出更好的候选答案，能否直接代替复核？** 在 100 道开发题上，CatBoost 从每题三个答案中选对 90 道。但将高分候选直接覆盖已复核的不同答案，分差超过 0.1 的 18 次替换中，有 9 次会引入错误。最后我用模型决定先查哪道题，答案仍按原文核实。

![不同分差阈值下的改答次数和新增错误](results/overview.svg)

## 三个需要分开看的结果

| 问题 | 实际观察 | 解释 |
|---|---|---|
| 证据能否排到前面 | 100 道开发题中，首段含答案文字的题数从 75 增至 80 | 前五段均覆盖 85 题，逐题看有 2 题新增、2 题掉出 |
| 模型能否在三个候选中选对 | 五折选对 90/100，单路候选分别为 87、88、77 | 68 题三个全对，1 题三个全错。在同时有对有错的 31 题里选对 22 题 |
| 是否应该改写已复核答案 | 18 次模拟替换中 9 次仍对、9 次由对变错 | 对照答案经过开发集调试，这组结果只能用于排查风险 |

原系统为 1,585 篇论文的 81,550 个段落建立索引。1,000 道正式题中，228 道进入优先复核队列，最终有 993 条主引文、7 次拒答。含模型辅助与人工复核的版本在 [Kaggle 校内赛](https://www.kaggle.com/competitions/sufe-nlp-26-autumn-project) 的历史提交分数为 **0.94600**。该分数来自存档，与三选一验证的 90/100 分属不同评测。正式题本地无金标，公开仓库无法重算榜单分数。

## 本地复算

使用 Python 3.11 以上，检索演示需要 SQLite FTS5。以下命令无需模型权重、网络或 API 密钥。

```bash
python audit.py --check
python demo.py
python audit.py --queue data/demo_queue.csv --threshold 0.10
python -m unittest discover -s tests -v
```

- 第一条从[四份汇总表](data/)复算检索变化、分组结果与阈值对照，检查总数、分组和区间边界，最后比对[参考结果](results/summary.json)。
- 第二条在自编的六段英文材料上运行 SQLite 检索，演示名次融合和数字、单位、出处核对。第二路名次为示例输入，未加载 MiniLM 或调用生成模型。
- 第三条读取[虚构候选](data/demo_queue.csv)，仅输出优先核查的编号及分差。严格大于阈值且文本有变化的记录才入队，相同文本、空格或大小写差异不会触发替换。示例输出依次为 sample-d 和 sample-a。

## 如何定位问题

**先区分没找到证据与读错证据。** 原系统用 SQLite FTS5 和 BM25 召回 24 段，MiniLM 交叉编码器重排后保留 5 段供 Qwen 阅读，同时保存论文、段落和最终引文。保留 BM25 首段有助于回查术语与数字。文字命中不能证明所引段落支持答案。

**按问题分折。** CatBoost PairLogit 的训练输入为每题三条候选，各有 35 个特征，覆盖候选一致性、答案形态、正文匹配、格式与引文。每折训练 80 题、验证 20 题，同一题的候选不会跨折。已复核答案只做事后对照，不参加训练或三选一。

**把模型评分与采取的行动分开。** [分差区间表](data/margin_bins.csv)中，每行表示候选最高分减已复核答案分数，区间左开右闭。文本未变的样本单列。分差是排序分数差，不是错误概率。即使阈值调到 2.0，也有 4 次模拟替换中的 2 次会引入错误。换数据后需要用独立标注样本重新评估。

## 可选训练

```bash
python -m pip install -r requirements-train.txt
python train.py
python train.py --features private/features.csv
```

不传文件时仅在 40 组随机合成数据上检查训练流程。自备 CSV 需包含 `group,slot,label,f0,...,f34`，每题三行，slot 取 0、1、2，label 为 0 或 1。训练入口拒绝重复候选和不完整题组。合成训练结果与上表无关。

## 公开边界与方法参考

我负责问答流程、候选排序实验与证据复查。公开版在 AI 辅助下将汇总评估、检索演示与训练适配拆开。原始封闭语料、题目、逐题答案、模型输出、竞赛提交文件和个人信息均不公开。原项目在本地重建索引、重训排序器并回放历史决策，五折分数与存档一致。回放使用已保存的阅读结果，并未重新生成全部答案。

检索与重排参考 [Sentence Transformers](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)，排序和分组参考 [CatBoost PairLogit](https://catboost.ai/docs/en/concepts/loss-functions-ranking) 与 [GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)。关于评分和行动阈值的区别，参见 [scikit-learn 的决策阈值说明](https://scikit-learn.org/stable/modules/classification_threshold.html)。
