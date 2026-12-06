# CFRR 方向调研与可落地方案（2026-12-06）

> 结论：CFRR 的临床逻辑成立，但“decoder 逐词复制 prior”在 MIMIC 上不成立
> （prior 与 current reference 的 ROUGE-L 仅 0.20–0.25）。最合理、最能落地到
> 当前 PriorRG/DCVR/RAC 资产、且有望提高 RCB 的做法是：
> **Longitudinal Reportability-Aware Preference Optimization (LRAPO)** —
> 用“current report vs prior report”和“mention vs omission”构造偏好对，
> 让模型在生成端学会“当前证据优先”，而不是复制 prior 原文。

## 1. 相关工作总结（2024–2026）

| 方向 | 代表工作 | 做法 | 与我们的关系 |
|---|---|---|---|
| 报告事后修订 | Rule Bank (2611.28281) | 用独立证据学习可执行规则库，局部修改报告 | 与 RAC 最接近；CT 上 CE-F1 +11.5；但仍是推理期 |
| 报告事后纠错 | CheXPoT (2611.00785) | 把 finding 拆成 predicate，用 Grad-CAM 验证并删 unsupported | 与 RAC veto 接近；precision 提升 |
| 报告纠错 benchmark | CorBenchX (2505.12057) | 合成 26k CXR 错误报告，评 VLM 纠错 | 说明纠错难；可做评测，不是方法 |
| 纵向生成 | CPVB-RG (2610.28289) | 当前/prior 图像的 cross-prior 视觉桥 | 用 prior 图像，不用 prior 文本 |
| 纵向生成 | TIM (2610.26271) | 两阶段：解耦时间 + 互相 refinement | 最接近“修订”，但复杂、非偏好优化 |
| 纵向推理 | STRIVE (2608.24237) | 多 agent 结构化 temporal reasoning + 验证 | 复杂；不适合单卡快速落地 |
| 纵向 grounding | CheXGround (2608.30758) | 解剖 ROI token + temporal region-phrase 对齐 | 架构重；不是文本修订 |
| 偏好优化（omission） | PU-DPO (2608.05341) | 把 blank 当 unlabeled，构造 mention/omit 对比对 | **最相关**；直接治漏报 |
| 偏好优化（hallucination） | CheXPO (2507.06959) | 反事实 rationale + hard example mining | 治幻觉；可借鉴 pair mining |
| 偏好优化（prior 幻觉） | DPO prior hallucination (2406.06496) | DPO 抑制“与不存在的 prior 比较” | 证明 DPO 能改 prior 相关行为 |
| 偏好优化（多目标） | MPO (2412.08901) | 多目标 reward + 偏好向量 | 可借鉴多目标（CheX/RadGraph/BLEU） |
| 偏好优化（临床对齐） | DPO-Clin (2608.08494) | entity-level 诊断 + 视觉 grounding 的偏好对 | 可借鉴 pair 构造 |
| 变化评测 | Rad-Δ / BrainDiff (2609.00593) | 变化聚焦 metric；发现 entity-overlap 指标偏袒错误变化 | 解释为什么 RCB/CheX 对 copy 不友好 |
| 报告审阅 benchmark | RADAR (2603.06681) | 图像 + 初步报告 + 候选编辑，分类 correction/addition/clarification | 与“修订”最接近的 benchmark，但不是方法 |

### 1.1 研究缺口

- PU-DPO 治 omission，但不利用 **longitudinal prior report**；
- DPO prior hallucination 只抑制“引用 prior”，不把 prior 当证据；
- Rule Bank / CheXPoT 是推理期后处理，受证据精度限制；
- TIM 做 mutual refinement，但不是 preference optimization，且复杂；
- 没有工作把 **prior report 作为纵向偏好信号 + reportability/omission 的 PU 处理**
  结合起来，用于 CXR 报告生成。

这正是我们可以占的位置。

## 2. 推荐方法：LRAPO

### 2.1 核心思想

不改 decoder 输入，不复制 prior 原文；用 **偏好对** 让模型学会：

1. **当前证据优先于 prior 文本**（纵向偏好）；
2. **该写的 finding 要写**（治 omission，PU 处理 blank）；
3. **没证据的 finding 不要写**（治 hallucination/过报）。

### 2.2 偏好对构造

输入 \(x\)：current image + prior image + clinical context（与现有 Stage 2 相同，
推理时不需要 prior report）。

| 类型 | preferred \(y_w\) | dispreferred \(y_l\) | 目的 |
|---|---|---|---|
| L（纵向） | current reference report | prior report | 不复制过时 prior |
| M（mention） | current report | current report 删掉某 finding 的句子 | 治漏报 |
| O（omit） | current report | current report + 无证据 finding 的句子 | 治过报 |
| H（prior 幻觉） | current report | current report + prior 里已 resolved 的句子 | 抑制 prior 幻觉 |

- L 对：只用“prior ≠ current”或至少一个 changed finding 的样本；
- M/O 对：用 mention probe 的高/低置信 finding，blank 按 PU 处理（不强行当负）；
- H 对：只用 prior 明确提到、但 current 证据/参考已 resolved/absent 的 finding；
- 所有对可按证据置信度加权；长度归一化，避免长短偏好。

### 2.3 训练

- Base：官方 PriorRG Stage 2（335M）；
- Policy：LoRA（decoder cross-attention/attention）或全参 5e-6；
- Reference：冻结的官方 Stage 2；
- Loss：

\[
\mathcal{L}_{DPO}=-\log\sigma\left(\beta\left[
(\log\pi_\theta(y_w|x)-\log\pi_{ref}(y_w|x))
-(\log\pi_\theta(y_l|x)-\log\pi_{ref}(y_l|x))\right]\right)
\]

- 长度归一化（按 token 平均 log-prob）；可选 SFT anchor / KL；
- 20k–50k pairs，1–2 epoch；单卡 3090 可行。

### 2.4 推理

- 单模型，输入仍只有 current/prior image + context；
- 可选叠加现有 DCVR/RAC（DCVR 选稿 + RAC 补写）进一步加；
- 不需要 prior report 在 decoder 里，避免 copy collapse。

## 3. 为什么它比 CFRR-v2 合理

| 维度 | CFRR-v2 | LRAPO |
|---|---|---|
| prior 报告用法 | decoder 逐词 prefix | 偏好信号（current vs prior） |
| 失败模式 | 抄 prior、不修订 | 不抄；学的是“当前证据优先” |
| 词表/措辞 | 受 prior 措辞限制 | 自由生成 current-style 文本 |
| 与 BLEU/CIDEr | 复制导致崩 | 不强制复制，保留生成分布 |
| 与现有资产 | 需 prefix 接口 | 用现有 Stage 2 + 报告/标签/探针 |
| 可叠加 RAC | 是 | 是（且可能互补） |

## 4. 预期收益与风险

### 预期

- L 对单独：change acc 提升、prior copy 下降；
- 加 M 对：CheX recall 提升（治漏报）；
- 加 O/H 对：CheX precision 提升（治过报/prior 幻觉）；
- 组合后 RCB 目标 +1–3pt；有望超过 RAC 单独（因为改的是生成端）。
- ABN 可直接外部验证（同一模型/同一对构造）。

### 风险与缓解

- DPO 不稳定/长度偏置：长度归一化、LoRA、小 LR、KL anchor、val 早停；
- 探针噪声：只用高置信 pairs；blank 按 PU；verify-after-edit 过滤；
- 过报：O/H 对 + precision 指标；
- 参考模型显存：LoRA + batch 2–4 + grad accum；参考模型冻结可半精度。

## 5. 落地 pilot（建议先做最小版）

### Pilot A（最便宜，2–3h）：L-only

- 20k train 有 prior 且至少一个 changed finding；
- 只构造 L 对（current vs prior）；
- LoRA DPO 1 epoch；val 2,113；
- 看：change acc、CheX、RCB、prior copy 率（ROUGE-L vs prior）。
- Go：RCB ≥ 官方 1.0527 或 change acc +2pt；再扩 M/O/H。

### Pilot B（如果 A 有信号）：L + M + O

- 加 mention/omit 对（probe 高/低置信 + canonical/prior 句子）；
- 20k pairs，1 epoch；val；
- 目标：CheX F1 +1–2pt，RCB ≥ 1.06。

### Pilot C（如果 B 有效）：全量 + test

- 137k train / 50k pairs；2 epoch；val 选模；test 只跑一次；
- ABN fine-tune/外部验证；消融（L/M/O/H）。

## 6. 备选方案

1. **Rule Bank for CXR**（2611.28281 思路）：推理期规则库修订，风险低，
   但 novelty 较弱、提升受证据精度限制；
2. **Counterfactual CFRR**：真实/删改 prefix 双版本 + change-weighted loss，
   直接修 copy，但 BLEU/CIDEr 受 lexical mismatch 限制；
3. **结构化 prior-state**：用 prior findings/change 标签做条件，生成 current
   report；改动大，和 CCST/CPCG 有相似风险。

## 7. 结论

- CFRR 的“修订”逻辑成立，但 raw-text copy-forward 与 MIMIC 的措辞/指标不匹配；
- **LRAPO 把纵向信号转成偏好，不复制文本**，是最合理、最可落地的方向；
- 先做 L-only 20k pilot（2–3h），有信号再加 M/O/H，最后全量 + test；
- 该方向与 DCVR/RAC 不冲突：LRAPO 改生成端，DCVR/RAC 仍是推理期增强。
