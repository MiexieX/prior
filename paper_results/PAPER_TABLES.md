# 论文主表指标版（MIMIC-CXR / MIMIC-ABN）

> 口径对齐原论文 Table 1：
> NLG 指标 = B-1, B-2, B-3, B-4, METEOR (MTR), ROUGE-L (R-L)；
> 临床指标 = CheXbert 的 P / R / F1（14 finding micro）。
> RadGraph / RCB 是你们后续评测额外用的综合指标，单独列一张表。
> 所有指标**越高越好**。

## 表 1：MIMIC-CXR test（3,852）

| 方法 | B-1 | B-2 | B-3 | B-4 | MTR | R-L | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 官方 Stage 2 | 0.412 | 0.290 | 0.220 | 0.175 | 0.190 | 0.324 | 0.541 | 0.485 | 0.511 |
| 自训练 Stage 2（epoch 21） | 0.406 | 0.283 | 0.215 | 0.171 | 0.187 | 0.323 | 0.538 | 0.494 | **0.515** |
| C consensus rerank | **0.418** | **0.293** | **0.222** | **0.176** | **0.191** | 0.324 | **0.548** | 0.500 | 0.523 |
| **官方 + DCVR** | 0.418 | 0.292 | 0.221 | 0.176 | 0.191 | 0.324 | 0.545 | **0.523** | **0.533** |

- DCVR 的 F1 最高（0.533），R（召回）最高（0.523）；P 略低于 C（0.545 vs 0.548）。
- 自训练模型 F1 略高于官方（0.515 vs 0.511），但 B-1–B-4、MTR、R-L 都略低。
- 官方 P/R/F1 与原论文 Table 1 的 0.541/0.485/0.511 一致。

### 表 1b：相对官方的差值（CXR）

| 方法 | B-1 | B-2 | B-3 | B-4 | MTR | R-L | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 自训练 Stage 2 | -0.006 | -0.006 | -0.005 | -0.004 | -0.002 | -0.001 | -0.003 | +0.009 | +0.004 |
| 官方 + DCVR | +0.006 | +0.003 | +0.002 | +0.001 | +0.002 | 0.000 | +0.004 | **+0.038** | **+0.022** |

## 表 2：MIMIC-ABN test（844）

| 方法 | B-1 | B-2 | B-3 | B-4 | MTR | R-L | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 作者官方 ABN 锚点 | 0.326 | 0.201 | **0.139** | **0.102** | 0.140 | **0.242** | 0.467 | 0.476 | 0.471 |
| 我们的 ABN 单路径（epoch 1） | 0.318 | 0.193 | 0.132 | 0.095 | 0.137 | 0.236 | 0.475 | 0.483 | 0.479 |
| candidate0 | 0.328 | 0.200 | 0.137 | 0.100 | 0.141 | 0.239 | 0.471 | 0.476 | 0.473 |
| **DCVR** | **0.331** | **0.202** | 0.138 | 0.099 | 0.142 | 0.238 | 0.456 | 0.509 | 0.481 |
| **DCVR + RAC** | 0.322 | 0.196 | 0.134 | 0.096 | **0.147** | 0.238 | 0.450 | **0.563** | **0.500** |

- ABN 上我们的单路径 RCB 0.7644，作者锚点 0.7735（差 0.9pt），属于基线基本复现。
- DCVR 把 B-1/B-2 和 F1 拉到 0.331/0.202/0.481；RAC 把 F1 拉到 0.500、R 拉到 0.563，但 B-4 降到 0.096。
- 作者锚点是论文 Table 1 的 PriorRG ABN 数字；我们的单路径是 ABN train 微调后的复现（epoch 1）。

## 表 3：RCB 组成（CXR + ABN）

### 3a. MIMIC-CXR

| 方法 | RadGraph | BLEU-4 | CheX F1 | RCB |
|---|---:|---:|---:|---:|
| 官方 Stage 2 | 0.296 | 0.175 | 0.511 | 0.982 |
| 自训练 Stage 2（epoch 21） | 0.292 | 0.171 | 0.515 | 0.978 |
| C consensus rerank | 0.295 | 0.176 | 0.523 | 0.994 |
| **官方 + DCVR** | **0.298** | 0.176 | **0.533** | **1.007** |
| 官方 + DCVR + RAC | **0.299** | **0.179** | **0.558** | **1.037** |

### 3b. MIMIC-ABN

| 方法 | RadGraph | BLEU-4 | CheX F1 | RCB |
|---|---:|---:|---:|---:|
| 作者官方 ABN 锚点 | 0.200 | **0.102** | 0.471 | 0.774 |
| 我们的 ABN 单路径（epoch 1） | 0.191 | 0.095 | 0.479 | 0.764 |
| candidate0 | 0.192 | 0.100 | 0.473 | 0.765 |
| **DCVR** | 0.193 | 0.099 | 0.481 | **0.774** |
| **DCVR + RAC** | **0.196** | 0.096 | **0.500** | **0.792** |

RCB = RadGraph partial + BLEU-4 + CheX-all micro F1。

## 表 4：显著性（paired bootstrap，2,000 次）

### 4a. CXR：DCVR vs 官方 / C

| 对比 | 指标 | diff | 95% CI | p |
|---|---|---:|---|---:|
| DCVR vs 官方 | CheX F1 | **+0.0220** | [+0.0161, +0.0279] | <0.0001 |
| DCVR vs 官方 | RadGraph | +0.0023 | [-0.0008, +0.0054] | 0.144 |
| DCVR vs 官方 | change acc | **+0.0346** | [+0.0266, +0.0427] | <0.0001 |
| DCVR vs 官方 | new/resolved recall | **+0.0232** | [+0.0026, +0.0430] | 0.033 |
| DCVR vs C | CheX F1 | **+0.0108** | [+0.0070, +0.0148] | <0.0001 |
| DCVR vs C | RadGraph | **+0.0024** | [+0.0003, +0.0044] | 0.022 |
| DCVR vs C | change acc | **+0.0230** | [+0.0179, +0.0282] | <0.0001 |
| DCVR vs C | new/resolved recall | +0.0043 | [-0.0111, +0.0190] | 0.619 |

### 4b. CXR：RAC vs DCVR（供参考）

| 指标 | diff | 95% CI | p |
|---|---:|---|---:|
| CheX F1 | **+0.0250** | [+0.0207, +0.0289] | <0.0001 |
| RadGraph | **+0.0012** | [+0.0004, +0.0020] | 0.007 |
| change acc | **+0.0555** | [+0.0497, +0.0613] | <0.0001 |
| new/resolved recall | **+0.0258** | [+0.0169, +0.0361] | <0.0001 |

### 4c. ABN：DCVR vs candidate0 / RAC vs DCVR

| 对比 | 指标 | diff | 95% CI | p |
|---|---|---:|---|---:|
| DCVR vs candidate0 | CheX F1 | +0.0081 | [-0.0015, +0.0181] | 0.095 |
| DCVR vs candidate0 | RadGraph | +0.0012 | [-0.0028, +0.0054] | 0.567 |
| DCVR vs candidate0 | change acc | **+0.0515** | [+0.0327, +0.0711] | <0.0001 |
| DCVR vs candidate0 | new/resolved recall | **+0.0656** | [+0.0194, +0.1161] | 0.002 |
| RAC vs DCVR | CheX F1 | **+0.0187** | [+0.0104, +0.0276] | <0.0001 |
| RAC vs DCVR | RadGraph | **+0.0029** | [+0.0011, +0.0049] | <0.0001 |
| RAC vs DCVR | change acc | **+0.0890** | [+0.0684, +0.1105] | <0.0001 |
| RAC vs DCVR | new/resolved recall | **+0.0410** | [+0.0084, +0.0775] | 0.012 |

> **自训练 vs 官方**：无法重算显著性，因为 epoch 21 的逐条报告已清理；
> 只剩聚合对比（`experiments/mimic_cxr/结果对比/official_vs_mine.csv`）：
> RCB -0.46pt、CheX F1 +0.33pt、RadGraph -0.37pt、B-4 -0.42pt、CIDEr -1.77pt。

## 表 5：指标含义（写论文时可直接用）

| 指标 | 含义 | 方向 |
|---|---|---|
| BLEU-1 / 2 / 3 / 4 | 与参考报告的 n-gram 精确率（带 brevity penalty）；B-4 最严格，是 NLG 主指标 | 越高越好 |
| METEOR (MTR) | 基于 unigram 对齐的 P/R，考虑词干/同义匹配和碎片惩罚，比 BLEU 更偏语义 | 越高越好 |
| ROUGE-L (R-L) | 生成报告与参考报告的最长公共子序列 F1，反映句子级结构/覆盖 | 越高越好 |
| CheXbert P / R / F1 | CheXbert 对 14 个胸片 finding 打标签后的 micro 精确率/召回率/F1；F1 是临床主指标 | 越高越好 |
| RadGraph partial | 生成报告与参考报告在实体（finding/解剖）和关系图上的部分匹配 F1，衡量临床事实/关系一致性 | 越高越好 |
| RCB | RadGraph partial + BLEU-4 + CheX-all F1 的复合指标 | 越高越好 |
| CIDEr | 基于 TF-IDF 的 n-gram 共识分数，对多参考/共识更敏感 | 越高越好 |
| change acc | 与参考报告相比，13 finding 的 new/resolved/stable 状态判断准确率 | 越高越好 |
| new/resolved recall | 真实 new/resolved finding 中被报告正确描述的比例 | 越高越好 |

补充：

- **BLEU 系列为什么 B-1 高、B-4 低**：n 越大匹配越难，B-4 更看重 4-gram 连续片段，
  所以 0.17 左右是正常量级，不是错误。
- **P/R/F1 是 CheXbert 临床标签口径**，不是分类任务里的 accuracy；blank 按 absent 处理。
- **RadGraph/RCB 不是原论文 Table 1 的指标**，是你们后续评测补充的；写论文时建议
  主表用 Table 1 口径，RadGraph/RCB 单独作为补充表或消融表。
- 官方 checkpoint 是 test-selected（作者 `val=test` bug），所以所有增益都是在偏强
  baseline 上取得的，论文里应注明。

## 数据来源

```text
CXR 官方/C/DCVR：experiments/mimic_cxr/candidates_4beam/scores.json、DCVR_test/scores.json
CXR 自训练：experiments/mimic_cxr/结果对比/official_vs_mine.csv
CXR RAC：experiments/mimic_cxr/RAC_test/scores.json
ABN 单路径：experiments/mimic_abn/report-generation-gpt2/finetune_20261203_223213/log_2026_12_03_22.log（epoch 1）
ABN candidate0/DCVR/RAC：experiments/mimic_abn/DCVR/eval_candidate0/scores.json、DCVR/eval/scores.json、RAC/scores.json
作者 ABN 锚点：原论文 Table 1
显著性：各结果目录下 significance_*/README.md
```
