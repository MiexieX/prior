# CFRR 失败机制诊断（2026-12-06）

val 1,083 条有 prior + 完整标签的样本：

| 样本类型 | n | prior→ref ROUGE-L | v2→ref | v2→prior | v2 copy frac | change acc prior | change acc v2 | changed-only acc prior→v2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stable-only | 767 | 0.251 | 0.261 | 0.771 | 75.4% | 1.000 | 0.967 | — |
| any-change | 316 | 0.202 | 0.223 | 0.791 | 75.6% | 0.511 | 0.563 | 0.000 → 0.133 |

## 结论

1. 71% 样本 stable-only，copy 是最优；模型在这部分正确。
2. 29% 有变化：prior 在 changed finding 上 0% 正确；v2 只纠正 13.3%，
   copy 比例不变 → 模型没有按变化切换行为。
3. prior 与 current reference 的 lexical overlap 很低（ROUGE-L 0.20–0.25）；
   prior 是内容草稿，不是措辞模板。逐词复制导致 BLEU/CIDEr 崩
   （v2 BLEU 0.091、CIDEr 0.106）。

## 根因

- LM 目标 + 高比例 stable token → copy 捷径；
- 没有 edit 监督（哪些 finding new/resolved、该删/改/加）；
- 当前报告是重新表述的，逐词复制 prior 不匹配 reference 写法。

## 可行 formulation

1. **Structured prior state（推荐）**：用 prior 的 CheXbert findings/change
   标签作为条件，不把 prior 原文塞 decoder；生成 current-style 报告。
2. **Counterfactual prefix + change-weighted loss**：同一目标配
   真实/删改 prefix 两个版本，changed token 加权；可修 copy，但 BLEU/CIDEr
   仍受 lexical mismatch 限制。
3. **改评测**：clinical revision 用 change faithfulness/edit precision，
   不把 BLEU/CIDEr 当主指标。

**判断：若目标是 RCB/BLEU，raw-text CFRR 不是合适的杠杆；结构化 prior-state
或生成端改进更靠谱。**
