# DCVR 主表与显著性（MIMIC-CXR test 3,852）

> RCB = RadGraph + BLEU-4 + CheX-all（作者定义）。
> DCVR 是在**官方 Stage 2 的 4-candidate 池**上做验证/重排；
> 自训练 Stage 2 是单路径 beam search，两者不是同一推理预算，不能直接当作
> “模型优劣”结论。

## 1. 主表

| 方法 | RadGraph | CheX-5 | CheX-all | P | R | BLEU-4 | METEOR | ROUGE-L | CIDEr | RCB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 官方 Stage 2 | 0.2955 | 0.5621 | 0.5114 | 0.5410 | 0.4850 | 0.1748 | 0.1895 | 0.3239 | 0.4070 | 0.9817 |
| 自训练 Stage 2（epoch 21） | 0.2918 | 0.5562 | **0.5151** | 0.5384 | 0.4938 | 0.1708 | 0.1871 | 0.3225 | 0.3896 | 0.9777 |
| C consensus rerank | 0.2954 | 0.5741 | 0.5226 | 0.5477 | 0.4997 | 0.1759 | 0.1909 | 0.3235 | **0.4180** | 0.9940 |
| **官方 + DCVR** | **0.2978** | **0.5832** | **0.5334** | 0.5448 | **0.5225** | **0.1758** | **0.1910** | 0.3237 | 0.4147 | **1.0069** |

### 1.1 相对官方的差值

| 方法 | RadGraph | CheX-5 | CheX-all | BLEU-4 | CIDEr | RCB |
|---|---:|---:|---:|---:|---:|---:|
| 自训练 Stage 2 | -0.0037 | -0.0059 | +0.0037 | -0.0040 | -0.0174 | **-0.0040** |
| 官方 + DCVR | +0.0023 | +0.0211 | +0.0220 | +0.0010 | +0.0077 | **+0.0252** |

- 自训练模型：CheX-all 略高（+0.37pt），但 RadGraph/BLEU/CIDEr 偏低，
  综合 RCB -0.40pt；主要差距在 CIDEr（-1.74pt）和 RadGraph（-0.37pt）。
- DCVR：RCB **+2.52pt**，CheX-all +2.20pt、CheX-5 +2.11pt、Recall +3.75pt；
  RadGraph/BLEU 小幅正，CIDEr +0.77pt。
- DCVR vs 自训练：RCB +2.92pt，但 DCVR 用 4 候选、自训练是单路径，
  不是同预算比较，只作为“相对你自己的模型”的参考。

## 2. 显著性（paired bootstrap，2,000 次，3,852 样本）

### 2.1 DCVR vs 官方 Stage 2

| 指标 | 官方 | DCVR | diff | 95% CI | p |
|---|---:|---:|---:|---|---:|
| CheX-all micro F1 | 0.5114 | 0.5334 | **+0.0220** | [+0.0161, +0.0279] | <0.0001 |
| RadGraph partial | 0.2955 | 0.2978 | +0.0023 | [-0.0008, +0.0054] | 0.144 |
| change acc | 0.6358 | 0.6703 | **+0.0346** | [+0.0266, +0.0427] | <0.0001 |
| new/resolved recall | 0.4406 | 0.4639 | **+0.0232** | [+0.0026, +0.0430] | 0.033 |

### 2.2 DCVR vs C consensus rerank（强推理基线）

| 指标 | C | DCVR | diff | 95% CI | p |
|---|---:|---:|---:|---|---:|
| CheX-all micro F1 | 0.5226 | 0.5334 | **+0.0108** | [+0.0070, +0.0148] | <0.0001 |
| RadGraph partial | 0.2954 | 0.2978 | **+0.0024** | [+0.0003, +0.0044] | 0.022 |
| change acc | 0.6473 | 0.6703 | **+0.0230** | [+0.0179, +0.0282] | <0.0001 |
| new/resolved recall | 0.4596 | 0.4639 | +0.0043 | [-0.0111, +0.0190] | 0.619 |

### 2.3 自训练 Stage 2 vs 官方

- **无法重算显著性**：自训练 epoch 21 的 per-sample 报告已清理，只剩
  `experiments/mimic_cxr/结果对比/official_vs_mine.csv` 的聚合指标。
- 聚合差值：RCB -0.46pt（官方 0.9823 → 自训练 0.9777，该评测批次），
  CheX-all +0.33pt、RadGraph -0.37pt、BLEU-4 -0.42pt、CIDEr -1.77pt。
  （与主表官方 0.9817 的 0.0006 差异来自两次生成的随机性。）

## 3. DCVR 主要贡献

**DCVR = Decoupled Clinical-state Verification & Reranking**（解耦临床状态验证与重排）。

### 3.1 做了什么

1. **冻结视觉编码器**：rad-dino 提 current/prior 图像特征（CLS + patch mean，
   1536 维），不训练生成器。
2. **两个 13-finding 状态探针**：current/prior 各一个 MLP，在 240k train 上
   训练；macro AUC current **0.827**、prior **0.823**。
3. **解析 transition**：不单独训练 transition head，直接用两个状态探针算
   - `P(new) = p_t · (1 - p_{t-1})`
   - `P(resolved) = (1 - p_t) · p_{t-1}`
   - `P(stable) = 其余`
   transition macro F1 从 0.415 提到 **0.536**，`P(change)` 对真实
   new/resolved 的 AUC **0.78**。
4. **候选级验证与重排**：官方 Stage 2 的 4 个 beam 候选，用 CheXbert 解析
   每个候选的 13 finding 状态；打分
   `score = weighted precision + λ · weighted coverage`，
   `w_j = 1 + α · P(change_j)`；val 选出 **λ=1.5, α=1.0**；选最高分。
5. **推理不需要 prior report**：只用 current/prior 图像 + context；
   生成器完全冻结。

### 3.2 贡献点

1. **把“变化推理”从语言模型里解耦出来**：用独立、轻量的图像状态验证器
   判断 new/resolved/stable，再重排候选；不需要重训生成器，也不受
   CCST 这类辅助 loss 干扰 LM 的问题影响。
2. **reference-free、prior-report-free 的纵向验证**：只依赖 prior 图像，
   不要求 prior 报告文本；与 Transition-Aware best-of-N（依赖 prior report）
   等方法形成差异。
3. **解析 transition**：两个状态探针即可得到变化概率，不需要单独训练
   transition head；transition F1 与 change AUC 明显提升。
4. **显著提升临床一致性**：相对官方 CheX-all +2.20pt（p<0.0001）、
   change acc +3.46pt（p<0.0001）、NR recall +2.32pt（p=0.033）；
   相对 C 仍有 CheX +1.08pt（p<0.0001）和 RadGraph +0.24pt（p=0.022）。
5. **给出候选池上限与后续方向**：4 候选 oracle RCB 1.0094，DCVR 1.0069，
   headroom 只有 +0.25pt；说明“只在候选池里选”已接近饱和，后续 RAC 的
   “池外补写”正是为了突破这个上限——这是 DCVR 作为第一篇贡献的边界，
   也是 RAC 的动机。

### 3.3 局限

- 只做候选选择，不能新增候选池里没有的 claim；oracle 上限仅 1.0094。
- 收益主要在 CheX/change，RadGraph/BLEU 增益小；CIDEr 略低于 C。
- NR recall 相对 C 不显著（C 本身已提升 recall）。
- 只在官方权重候选池上验证；自训练权重 + DCVR 未做（checkpoint 已删）。
- 官方 checkpoint 是 test-selected（作者 val=test bug），所以增益是在
  偏强 baseline 上取得的，属于保守结论。

## 4. 数据来源

```text
官方/DCVR/C：experiments/mimic_cxr/DCVR_test/scores.json
自训练：experiments/mimic_cxr/结果对比/official_vs_mine.csv
显著性：experiments/mimic_cxr/DCVR_test/significance_vs_{official,C}/README.md
探针：experiments/mimic_cxr/probes_240k/probe_verify/probe_metrics.json
```
