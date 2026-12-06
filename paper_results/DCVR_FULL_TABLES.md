# DCVR 全指标主表（CXR + ABN）

> 主表使用全指标：RadGraph、CheX-5、CheX-all、P/R、BLEU-4、METEOR、
> ROUGE-L、CIDEr、RCB = RadGraph + BLEU-4 + CheX-all。
> 所有指标越高越好。
> **4 候选的 C consensus / candidate0 不放进主表**；它们只作为显著性对照
> （DCVR vs C、DCVR vs candidate0），因为主表要回答的是
> “官方/自训练 → DCVR → +RAC”的提升，而不是候选池内部比较。
> 注：DCVR 本身是在官方 Stage 2 的 4 个 beam 候选上做验证/重排。

## 表 1：MIMIC-CXR test（3,852）

| 方法 | RadGraph | CheX-5 | CheX-all | P | R | BLEU-4 | METEOR | R-L | CIDEr | **RCB** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 官方 Stage 2 | 0.2955 | 0.5621 | 0.5114 | 0.5410 | 0.4850 | 0.1748 | 0.1895 | 0.3239 | 0.4070 | 0.9817 |
| 自训练 Stage 2（epoch 21） | 0.2918 | 0.5562 | 0.5151 | 0.5384 | 0.4938 | 0.1708 | 0.1871 | 0.3225 | 0.3896 | 0.9777 |
| **官方 + DCVR** | **0.2978** | **0.5832** | **0.5334** | 0.5448 | **0.5225** | **0.1758** | **0.1910** | 0.3237 | 0.4147 | **1.0069** |
| **Δ DCVR vs 官方** | **+0.0023** | **+0.0211** | **+0.0220** | +0.0038 | **+0.0375** | +0.0010 | +0.0015 | -0.0002 | +0.0077 | **+0.0252** |
| 官方 + DCVR + RAC | **0.2990** | **0.6122** | **0.5584** | 0.5372 | **0.5813** | **0.1794** | **0.1953** | 0.3215 | 0.3902 | **1.0368** |
| **Δ RAC vs DCVR** | +0.0012 | **+0.0290** | **+0.0250** | -0.0076 | **+0.0588** | +0.0036 | +0.0043 | -0.0022 | -0.0245 | **+0.0299** |
| **Δ RAC vs 官方（总）** | +0.0035 | **+0.0501** | **+0.0470** | -0.0038 | **+0.0963** | +0.0046 | +0.0058 | -0.0024 | -0.0168 | **+0.0551** |

### 表 1b：相对官方 Stage 2 的差值

| 方法 | RadGraph | CheX-5 | CheX-all | P | R | B-4 | MTR | R-L | CIDEr | RCB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 自训练 Stage 2 | -0.0037 | -0.0059 | +0.0037 | -0.0026 | +0.0088 | -0.0040 | -0.0024 | -0.0014 | -0.0174 | **-0.0040** |
| 官方 + DCVR | +0.0023 | **+0.0211** | **+0.0220** | +0.0038 | **+0.0375** | +0.0010 | +0.0015 | -0.0002 | +0.0077 | **+0.0252** |
| DCVR + RAC（vs DCVR） | +0.0012 | +0.0290 | +0.0250 | -0.0076 | +0.0588 | +0.0036 | +0.0043 | -0.0022 | -0.0245 | **+0.0299** |

- DCVR 的增益集中在 **CheX-5 +2.11pt、CheX-all +2.20pt、Recall +3.75pt、RCB +2.52pt**。
- 自训练模型：CheX-all 略高（+0.37pt），但 CIDEr/RadGraph 偏低，RCB -0.40pt。
- RAC 在 DCVR 基础上再 +2.99pt RCB，但 CIDEr -2.45pt（唯一明确 trade-off）。

## 表 2：MIMIC-ABN test（844）

| 方法 | RadGraph | CheX-5 | CheX-all | P | R | BLEU-4 | METEOR | R-L | CIDEr | **RCB** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 作者官方 ABN 锚点 | **0.2000** | 0.5151 | 0.4714 | 0.4672 | 0.4757 | **0.1021** | 0.1402 | **0.2423** | — | 0.7735 |
| 我们的 ABN 单路径（epoch 1） | 0.1907 | 0.5175 | 0.4790 | 0.4751 | 0.4829 | 0.0947 | 0.1372 | 0.2361 | 0.1628 | 0.7644 |
| **ABN + DCVR** | 0.1930 | **0.5183** | **0.4813** | 0.4562 | **0.5093** | 0.0994 | 0.1424 | 0.2379 | **0.1902** | **0.7737** |
| **Δ DCVR vs 单路径** | +0.0023 | +0.0008 | +0.0023 | -0.0189 | **+0.0264** | +0.0047 | +0.0052 | +0.0018 | **+0.0274** | **+0.0093** |
| **ABN + DCVR + RAC** | **0.1959** | **0.5385** | **0.5000** | 0.4499 | **0.5626** | 0.0958 | **0.1474** | 0.2381 | 0.1851 | **0.7917** |
| **Δ RAC vs DCVR** | +0.0029 | **+0.0202** | **+0.0187** | -0.0063 | **+0.0533** | -0.0036 | +0.0050 | +0.0002 | -0.0051 | **+0.0180** |
| **Δ RAC vs 作者锚点** | -0.0041 | **+0.0234** | **+0.0286** | -0.0173 | **+0.0869** | -0.0063 | +0.0072 | -0.0042 | — | **+0.0182** |

### 表 2b：相对“我们的 ABN 单路径”的差值

| 方法 | RadGraph | CheX-5 | CheX-all | P | R | B-4 | MTR | R-L | CIDEr | RCB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ABN + DCVR | +0.0023 | +0.0008 | +0.0023 | -0.0189 | **+0.0264** | +0.0047 | +0.0052 | +0.0018 | **+0.0274** | **+0.0093** |
| ABN + DCVR + RAC | +0.0052 | **+0.0210** | **+0.0210** | -0.0252 | **+0.0797** | +0.0011 | **+0.0102** | +0.0020 | **+0.0223** | **+0.0273** |

- 相对我们的 ABN 单路径：DCVR RCB **+0.93pt**，RAC 再 +1.80pt，总 +2.73pt。
- 相对作者锚点：DCVR RCB 0.7737 ≈ 锚点 0.7735；RAC 0.7917 **+1.82pt**。
- 作者锚点的 B-4/RadGraph 更高，但 CheX F1/R 较低；RAC 的 F1 0.500 vs 0.471。
- 作者锚点没有 CIDEr，表中用 “—”。

## 表 3：显著性（paired bootstrap，2,000 次）

### 3a. CXR：DCVR vs 官方 / C（C 仅作对照）

| 对比 | 指标 | diff | 95% CI | p |
|---|---|---:|---|---:|
| DCVR vs 官方 | CheX-all | **+0.0220** | [+0.0161, +0.0279] | <0.0001 |
| DCVR vs 官方 | RadGraph | +0.0023 | [-0.0008, +0.0054] | 0.144 |
| DCVR vs 官方 | change acc | **+0.0346** | [+0.0266, +0.0427] | <0.0001 |
| DCVR vs 官方 | new/resolved recall | **+0.0232** | [+0.0026, +0.0430] | 0.033 |
| DCVR vs C | CheX-all | **+0.0108** | [+0.0070, +0.0148] | <0.0001 |
| DCVR vs C | RadGraph | **+0.0024** | [+0.0003, +0.0044] | 0.022 |
| DCVR vs C | change acc | **+0.0230** | [+0.0179, +0.0282] | <0.0001 |
| DCVR vs C | new/resolved recall | +0.0043 | [-0.0111, +0.0190] | 0.619 |

### 3b. ABN：DCVR vs candidate0（candidate0 仅作对照）, RAC vs DCVR

| 对比 | 指标 | diff | 95% CI | p |
|---|---|---:|---|---:|
| DCVR vs candidate0 | CheX-all | +0.0081 | [-0.0015, +0.0181] | 0.095 |
| DCVR vs candidate0 | RadGraph | +0.0012 | [-0.0028, +0.0054] | 0.567 |
| DCVR vs candidate0 | change acc | **+0.0515** | [+0.0327, +0.0711] | <0.0001 |
| DCVR vs candidate0 | new/resolved recall | **+0.0656** | [+0.0194, +0.1161] | 0.002 |
| RAC vs DCVR | CheX-all | **+0.0187** | [+0.0104, +0.0276] | <0.0001 |
| RAC vs DCVR | RadGraph | **+0.0029** | [+0.0011, +0.0049] | <0.0001 |
| RAC vs DCVR | change acc | **+0.0890** | [+0.0684, +0.1105] | <0.0001 |
| RAC vs DCVR | new/resolved recall | **+0.0410** | [+0.0084, +0.0775] | 0.012 |

> **自训练 vs 官方**：无法重算显著性（逐条报告已清理）；聚合差值为
> RCB -0.46pt、CheX F1 +0.33pt、RadGraph -0.37pt、B-4 -0.42pt、CIDEr -1.77pt。

## 表 4：指标含义

| 指标 | 含义 | 方向 |
|---|---|---|
| RadGraph | 生成/参考报告的实体+关系图 partial F1，衡量临床事实与关系一致性 | 越高越好 |
| CheX-5 | 5 个常见 finding（Atelectasis、Cardiomegaly、Consolidation、Edema、Pleural Effusion）的 CheXbert micro F1 | 越高越好 |
| CheX-all | 14 个 finding 的 CheXbert micro F1，是临床主指标 | 越高越好 |
| P / R | CheXbert 14-finding micro 精确率/召回率 | 越高越好 |
| BLEU-4 | 4-gram 精确率（带 brevity penalty），NLG 主指标 | 越高越好 |
| METEOR | unigram 对齐 P/R + 词干/同义匹配 + 碎片惩罚 | 越高越好 |
| R-L (ROUGE-L) | 最长公共子序列 F1，反映句子级覆盖/结构 | 越高越好 |
| CIDEr | TF-IDF n-gram 共识分数 | 越高越好 |
| **RCB** | RadGraph + BLEU-4 + CheX-all | 越高越好 |
| change acc / NR recall | 13 finding 的 new/resolved/stable 状态准确率 / new-resolved 召回率 | 越高越好 |

补充：

- **为什么主表不放 C/candidate0**：它们和 DCVR 一样用 4 候选，属于“同一候选池
  内部比较”，不是“官方单路径 → 我的方法”的提升；放在显著性/附录即可。
- DCVR 的 caption 要写清楚：DCVR 在官方 Stage 2 的 4 个 beam 候选上做验证重排，
  不重训生成器，不需要 prior report。
- 官方 checkpoint 是 test-selected（作者 `val=test` bug），所有增益都是在偏强
  baseline 上取得的，论文中应注明。
- ABN 的“作者官方 ABN 锚点”来自原论文 Table 1；我们的单路径是 ABN train 微调
  后的复现（epoch 1），两者不是同一 checkpoint，比较时需说明。

## 数据来源

```text
CXR 官方/DCVR：experiments/mimic_cxr/candidates_4beam/scores.json、DCVR_test/scores.json
CXR 自训练：experiments/mimic_cxr/结果对比/official_vs_mine.csv
CXR RAC：experiments/mimic_cxr/RAC_test/scores.json
ABN 单路径：experiments/mimic_abn/report-generation-gpt2/finetune_20261203_223213/log_2026_12_03_22.log（epoch 1）
ABN DCVR/RAC：experiments/mimic_abn/DCVR/eval/scores.json、RAC/scores.json
作者 ABN 锚点：原论文 Table 1
显著性：各结果目录下 significance_*/README.md
```
