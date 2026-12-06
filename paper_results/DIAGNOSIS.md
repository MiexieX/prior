# 为什么 RCB 分数不高：逐项诊断（2026-12-06）

> 结论先行：当前 DCVR+RAC 的增益 **84% 来自 CheX**，而 RAC 的插入
> precision 只有约 40%；**完美过滤 false insertions 也只能把 CheX F1
> 从 +2.5pt 提到 +5.1pt（RCB 约 1.06）**。再往上必须改生成端或证据端，
> 不是再调编辑阈值。

## 1. RCB 增益分解（CXR test 3,852）

| 方法 | RadGraph | BLEU-4 | CheX-all | RCB |
|---|---:|---:|---:|---:|
| 官方 | 0.2955 | 0.1748 | 0.5114 | 0.9817 |
| DCVR | 0.2978 | 0.1758 | 0.5334 | 1.0069 |
| RAC | 0.2990 | 0.1794 | 0.5584 | 1.0368 |
| RAC − DCVR | +0.0012 | +0.0036 | +0.0250 | +0.0299 |
| 占 RCB 增益 | 4% | 12% | **84%** | 100% |

- RadGraph 和 BLEU-4 几乎不动；RAC 的收益几乎全是 CheX。
- 这意味着：想显著提高 RCB，必须提高 CheX（precision/recall）或改
  RadGraph/BLEU 的生成质量，单靠编辑阈值不够。

## 2. CheX 的 precision/recall 结构（13 finding，test）

| 方法 | P | R | F1 |
|---|---:|---:|---:|
| 官方 | 0.4267 | 0.5128 | 0.4658 |
| DCVR | 0.4276 | 0.5578 | 0.4841 |
| RAC | 0.4245 | **0.6331** | 0.5083 |

- RAC 把 recall 从 0.558 拉到 0.633，但 **precision 从 0.428 降到 0.425**。
- 也就是说 RAC 主要是在“多写”，而不是“写得更准”。

### 2.1 逐 finding F1（官方 → DCVR → RAC）

| finding | official | DCVR | RAC | RAC−official |
|---|---:|---:|---:|---:|
| Enlarged Cardiomediastinum | 0.151 | 0.151 | 0.158 | +0.008 |
| Cardiomegaly | 0.577 | 0.599 | 0.624 | +0.047 |
| Lung Opacity | 0.405 | 0.433 | 0.469 | +0.064 |
| Lung Lesion | 0.101 | 0.100 | 0.225 | +0.124 |
| Edema | 0.353 | 0.390 | 0.421 | +0.068 |
| Consolidation | 0.164 | 0.185 | 0.233 | +0.070 |
| Pneumonia | 0.139 | 0.136 | 0.145 | +0.006 |
| Atelectasis | 0.404 | 0.428 | 0.478 | +0.075 |
| Pneumothorax | 0.377 | 0.361 | 0.394 | +0.017 |
| Pleural Effusion | 0.643 | 0.654 | 0.672 | +0.029 |
| Pleural Other | 0.128 | 0.132 | 0.132 | +0.004 |
| Fracture | 0.063 | 0.025 | 0.097 | +0.035 |
| Support Devices | 0.725 | 0.745 | 0.755 | +0.030 |

- 最弱：Fracture 0.097、Enlarged Cardiomediastinum 0.158、Pneumonia 0.145、
  Pleural Other 0.132、Lung Lesion 0.225、Consolidation 0.233。
- 这些低频/难 finding 的 F1 远低于 Cardiomegaly/Support Devices，直接拖累
  micro/macro；RAC 对它们的帮助也有限（Pneumonia +0.006、Pleural Other +0.004）。

## 3. RAC 插入精度与“假阳性税”（test）

按 CheXbert 指标口径（reference blank = absent），log 了 1,873 个候选：

- 接受 1,457 条插入，**582 true / 875 false = 39.95% precision**。
  （此前记忆里的 45.8% 是较宽松口径；以指标口径为准。）
- per-source：
  - prior_clean：555 条，46.8%
  - prior_multi：267 条，39.0%
  - canonical：635 条，**34.3%**
- prior 提及：971 条，44.8%；未提及：486 条，30.2%。

### 3.1 模拟：如果插入是 oracle（只保留 true）

| 策略 | CheX P | CheX R | CheX F1 | ΔF1 |
|---|---:|---:|---:|---:|
| DCVR baseline | 0.4276 | 0.5578 | 0.4841 | — |
| 实际 RAC（全部插入） | 0.4238 | 0.6378 | 0.5093 | +2.52pt |
| **oracle filter（只留 true）** | 0.4607 | 0.6378 | **0.5349** | **+5.09pt** |
| prior-only | 0.4295 | 0.6176 | 0.5066 | +2.26pt |
| p≥0.8 | 0.4243 | 0.6004 | 0.4972 | +1.31pt |
| p≥0.9 | 0.4284 | 0.5707 | 0.4894 | +0.53pt |
| source=prior_clean | 0.4298 | 0.5935 | 0.4986 | +1.45pt |
| source=canonical | 0.4223 | 0.5877 | 0.4915 | +0.74pt |

- **假阳性把 CheX F1 的潜在增益吃掉了一半**（+5.09 → +2.52）。
- 如果能把插入精度提到 oracle，RCB 大约从 1.037 到 **1.062**；
  仍然不是 1.1+。
- 高阈值（p≥0.8/0.9）precision 没明显升、recall 掉得快：mention probe 的
  高精度尾部太小，单靠阈值无法解决。

## 4. 候选池上限（DCVR 的天花板）

- 4-beam 候选池 oracle（reference 选）RCB **1.0094**；DCVR 1.0069；
  headroom 只有 **+0.25pt**。
- oracle 的 RadGraph 0.3007 / CheX 0.5315 / BLEU 0.1772 / CIDEr 0.4286。
- 也就是说：**只靠 4 个候选里选，RCB 不可能超过 ~1.01**；RAC 是靠“候选池外
  的补写”才到 1.037。要更高，必须扩候选/改生成。

## 5. 生成长度/截断

| 方法 | gen tokens mean | ref tokens mean | gen≥100 tokens |
|---|---:|---:|---:|
| 官方 | 72.4 | 79.6 | 1.1% |
| DCVR | 74.1 | 79.6 | 1.5% |
| RAC | 79.0 | 79.6 | 12.6% |

- 官方生成没有被 100-token 上限严重截断（只有 1.1% 到 100）；
  长度不是主要瓶颈。
- RAC 后 12.6% 超过 100 token，但这是编辑后的长度，不是生成截断。

## 6. 与论文 Table 1 的关系

- 官方 Stage 2 的数字（B-4 0.175 / CheX F1 0.511）与论文 Table 1 完全一致；
  论文里它已经是表内最高（其他方法 B-4 0.113–0.139、CheX F1 0.311–0.473）。
- 所以“分数不高”不是复现错，而是：
  1. 官方 base 已经很强（且是 test-selected），提升空间被压缩；
  2. RCB 是 CheX 主导，RAC 的增益集中在 CheX recall；
  3. 证据精度（reportability）限制了 CheX precision，假阳性吃掉一半增益；
  4. 稀有 finding 的 F1 很低，base generator 的能力是硬上限。

## 7. 根因排序

1. **RAC 插入 precision ~40%**（canonical 34% 最差）：假阳性吃掉约 2.6pt
   CheX F1；证据/reportability 是第一位瓶颈。
2. **Base generator 的稀有 finding 与 RadGraph/BLEU**：13-finding F1 0.484
   （DCVR），Fracture 0.025、Lung Lesion 0.10、Pneumonia 0.14；RadGraph
   0.298、BLEU 0.176 本身很低，RAC 几乎不改。
3. **4-beam 候选池太窄**：oracle 只 +0.25pt；选择类方法上限 ~1.01。
4. **RCB 指标结构**：84% 增益来自 CheX；CIDEr 还下降；单点 RCB 提升
   容易被 CheX precision 抵消。
5. **评测/标签噪声**：blank=absent、test-selected baseline、低频 finding
   样本少；这些让“分数”更难做高。

## 8. 对应的可行方向（按性价比）

1. **先修插入 precision**（不改生成器，1–2 天）：
   - canonical 只保留高精度模板，或默认只用 prior_clean（46.8% vs 34.3%）；
   - prior-gated + context-conditioned reportability（indication/history）；
   - hard-negative mining / 校准 mention probe；
   - 目标：插入 precision 40% → 55–60%，CheX F1 可多 +1–2pt。
2. **再修生成端**（3–5 天，风险高）：
   - 更多/更多样候选（8/16 beam、diverse beam）扩 oracle；
   - RCB/CheX reward 的 SCST/DPO/拒绝采样微调；
   - 稀有 finding 过采样/辅助监督。
3. **不要继续加推理期阈值模块**：oracle 分析显示上限约 1.06；再调阈值
   收益很小。

## 9. 数据来源

```text
官方/DCVR/RAC test CSV：candidates_4beam/、DCVR_test/、RAC_test/
逐 finding：experiments/paper_results/per_finding_test.json
RAC 插入日志：experiments/mimic_cxr/RAC_test/logged_precision/insertions.csv
候选池 oracle：DCVR_test/scores.json（oracle_change）
论文 Table 1：PriorRG PDF（B-4 0.175 / CheX F1 0.511）
```
