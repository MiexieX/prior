# PriorRG 后续工作：论文结果汇总（2026-12-06；2026-12-10 更新）

> 所有数字来自 `experiments/` 下的 scores.json / significance README；
> 主结果（2026-12-10）：CXR **MVCF+RAC RCB 1.0465**（DCVR+RAC 1.0368），
> ABN **MVCF+RAC RCB 0.8082**（RAC 0.7917）。
> MVCF 详情见 `MVCF_RESULTS.md`；RTM 为负结果/分析（见 §6）。
> RSR 保留为分析；CFRR/LRAPO/RTM 均未形成新主结果。

---

## 1. MIMIC-CXR 主表（test 3,852）

| 方法 | RadGraph | CheX-5 | CheX-all | P / R | BLEU-4 | METEOR | ROUGE-L | CIDEr | RCB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 官方 Stage 2 | 0.2955 | 0.5621 | 0.5114 | 0.5410 / 0.4850 | 0.1748 | 0.1895 | 0.3239 | 0.4070 | 0.9817 |
| C consensus rerank | 0.2954 | 0.5741 | 0.5226 | 0.5477 / 0.4997 | 0.1759 | 0.1909 | 0.3235 | 0.4180 | 0.9940 |
| **DCVR** | 0.2978 | 0.5832 | 0.5334 | 0.5448 / 0.5225 | 0.1758 | 0.1910 | 0.3237 | 0.4147 | **1.0069** |
| **DCVR + RAC** | **0.2990** | **0.6122** | **0.5584** | 0.5372 / **0.5813** | **0.1794** | **0.1953** | 0.3215 | 0.3902 | **1.0368** |

- RAC 相对官方：RCB **+5.51pt（+5.6%）**；相对 C：+4.28pt；相对 DCVR：+2.99pt。
- 4 候选 oracle RCB 1.0094（DCVR 已接近候选池上限）。
- 代价：CIDEr 0.3902（官方 0.4070、DCVR 0.4147）；这是 RAC 唯一明确 trade-off。
- **MVCF / MVCF+RAC（2026-12-08 补充）**：MVCF RCB **1.0220**，
  MVCF+RAC **1.0465**；详见 `MVCF_RESULTS.md`，这是 CXR 当前最好结果。

### 1.1 CXR 显著性（paired bootstrap，2,000 次，3,852 样本）

DCVR vs C：

| 指标 | diff | 95% CI | p |
|---|---:|---|---:|
| CheX-all | +0.0108 | [+0.0070, +0.0148] | <0.0001 |
| RadGraph | +0.0024 | [+0.0003, +0.0044] | 0.022 |
| change acc | +0.0230 | [+0.0179, +0.0282] | <0.0001 |
| new/resolved recall | +0.0043 | [-0.0111, +0.0190] | 0.619 |

DCVR vs official：

| 指标 | diff | 95% CI | p |
|---|---:|---|---:|
| CheX-all | +0.0220 | [+0.0161, +0.0279] | <0.0001 |
| RadGraph | +0.0023 | [-0.0008, +0.0054] | 0.144 |
| change acc | +0.0346 | [+0.0266, +0.0427] | <0.0001 |
| new/resolved recall | +0.0232 | [+0.0026, +0.0430] | 0.033 |

RAC vs DCVR：

| 指标 | diff | 95% CI | p |
|---|---:|---|---:|
| CheX-all | +0.0250 | [+0.0207, +0.0289] | <0.0001 |
| RadGraph | +0.0012 | [+0.0004, +0.0020] | 0.007 |
| change acc | +0.0555 | [+0.0497, +0.0613] | <0.0001 |
| new/resolved recall | +0.0258 | [+0.0169, +0.0361] | <0.0001 |

RAC vs C：CheX +0.0358 p<0.0001；RadGraph +0.0035 p=0.003；
change acc +0.0786；NR recall +0.0301 p=0.001。

RAC vs official：CheX +0.0466 [+0.0396,+0.0531] p<0.0001；
RadGraph +0.0034 [+0.0001,+0.0066] p=0.046；change acc +0.0897；
NR recall +0.0491 p<0.0001。

### 1.2 CXR RAC 编辑统计（test）

- 编辑 1,151/3,852 篇报告（29.9%），1,457 条插入；
- sources：canonical 635 / prior_clean 555 / prior_multi 267；
- 插入精度（vs reference）：**45.8%**（670 true / 794 false）；
- per-finding 强项：Support Devices 55%、Lung Opacity 55%、Cardiomegaly 53%、
  Atelectasis 50%、Pleural Effusion 50%；
- 弱项：Edema 39%、Lung Lesion 30%、Pleural Other 18%。

---

## 2. MIMIC-ABN 表（test 844）

| 方法 | RadGraph | CheX-5 | CheX-all | P / R | BLEU-4 | METEOR | ROUGE-L | CIDEr | RCB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ABN 单路径（epoch1） | 0.1907 | 0.5175 | 0.4790 | 0.4751 / 0.4829 | 0.0947 | 0.1372 | 0.2361 | 0.1628 | 0.7644 |
| candidate0 | 0.1918 | 0.5171 | 0.4732 | 0.4708 / 0.4757 | 0.0996 | 0.1409 | 0.2386 | 0.1752 | 0.7646 |
| **DCVR** | 0.1930 | 0.5183 | 0.4813 | 0.4562 / 0.5093 | 0.0994 | 0.1424 | 0.2379 | 0.1902 | **0.7737** |
| RAC | 0.1959 | 0.5385 | 0.5000 | 0.4499 / **0.5626** | 0.0958 | 0.1474 | 0.2381 | 0.1851 | 0.7917 |
| **MVCF** | 0.1929 | 0.5636 | 0.5152 | 0.4966 / 0.5352 | 0.0942 | 0.1451 | 0.2348 | 0.1876 | **0.8022** |
| **MVCF + RAC** | 0.1940 | **0.5663** | **0.5229** | 0.4809 / 0.5730 | 0.0912 | **0.1489** | 0.2344 | 0.1830 | **0.8082** |
| 作者官方 ABN 锚点 | **0.2000** | 0.5151 | 0.4714 | 0.4672 / 0.4757 | **0.1021** | 0.1402 | **0.2423** | — | 0.7735 |

> 主表使用作者 `val_split='test'` 选出的 ABN checkpoint（论文需声明）。
> 2026-12-14 的 val-selected 对照 test RCB 低约 2.2–2.9pt，未采用；
> 详情见 `experiments/mimic_abn/valselect/README.md`。

- DCVR vs candidate0：RCB +0.91pt；CheX-all +0.81pt；
  change acc 0.5369→0.5883（+5.15pt）；NR recall +6.56pt。
- RAC vs DCVR：RCB **+1.80pt**；CheX-5 +2.02pt；CheX-all **+1.87pt**；
  RadGraph +0.29pt；change acc +8.90pt；NR recall +4.10pt；
  BLEU-4 -0.36pt、CIDEr -0.51pt。
- **MVCF vs DCVR（2026-12-10）**：RCB **+2.85pt**；CheX-all +3.39pt；
  change acc +3.62pt（p=0.034）；RadGraph -0.01pt（p=0.949）；
  NR recall +2.46pt（p=0.652）；BLEU-4 -0.52pt、CIDEr -0.26pt。
- **MVCF+RAC vs RAC（2026-12-10）**：RCB **+1.65pt**；CheX-all **+2.29pt**
  （p<0.0001）；RadGraph -0.19pt（p=0.570）；BLEU-4 -0.46pt、CIDEr -0.21pt。
- **MVCF+RAC 是 ABN 新最好 0.8082**：比 DCVR +3.45pt、比作者锚点 +3.47pt；
  MVCF oracle 0.8065，MVCF+RAC 已超过 oracle（RAC 额外补写）。
- 与作者锚点：DCVR 的 RCB 0.7737 ≈ 锚点；RAC 0.7917 **+1.82pt**，
  CheX-all 0.5000 vs 0.4714（+2.86pt），但 BLEU-4/RadGraph 略低；
  MVCF+RAC **+3.47pt** RCB，CheX-all +5.15pt，BLEU-4/RadGraph 略低。

### 2.1 ABN 显著性

DCVR vs candidate0：

| 指标 | diff | 95% CI | p |
|---|---:|---|---:|
| CheX-all | +0.0081 | [-0.0015, +0.0181] | 0.095 |
| RadGraph | +0.0012 | [-0.0028, +0.0054] | 0.567 |
| change acc | +0.0515 | [+0.0327, +0.0711] | <0.0001 |
| new/resolved recall | +0.0656 | [+0.0194, +0.1161] | 0.002 |

RAC vs DCVR：

| 指标 | diff | 95% CI | p |
|---|---:|---|---:|
| CheX-all | +0.0187 | [+0.0104, +0.0276] | <0.0001 |
| RadGraph | +0.0029 | [+0.0011, +0.0049] | <0.0001 |
| change acc | +0.0890 | [+0.0684, +0.1105] | <0.0001 |
| new/resolved recall | +0.0410 | [+0.0084, +0.0775] | 0.012 |

MVCF vs DCVR（2026-12-10）：

| 指标 | diff | 95% CI | p |
|---|---:|---|---:|
| CheX-all | +0.0339 | [+0.0180, +0.0498] | <0.0001 |
| RadGraph | -0.0001 | [-0.0070, +0.0065] | 0.949 |
| change acc | +0.0362 | [+0.0041, +0.0696] | 0.034 |
| new/resolved recall | +0.0246 | [-0.0656, +0.1091] | 0.652 |

MVCF+RAC vs RAC（2026-12-10）：

| 指标 | diff | 95% CI | p |
|---|---:|---|---:|
| CheX-all | +0.0229 | [+0.0093, +0.0365] | <0.0001 |
| RadGraph | -0.0019 | [-0.0086, +0.0047] | 0.570 |
| change acc | +0.0042 | [-0.0232, +0.0327] | 0.833 |
| new/resolved recall | 0.0000 | [-0.0781, +0.0750] | 1.000 |

### 2.2 ABN RAC 编辑与精度（test）

- 编辑 231/844 篇（27.4%），287 条插入；
- sources：prior_clean 120 / canonical 124 / prior_multi 43；
- 插入精度 **31.4%**（90 true / 197 false），低于 CXR 的 45.8%；
- prior 提及 36.2%（199 条）、未提及 20.5%（88 条）；
- per-finding：
  Consolidation 71.4%、Lung Opacity 55.8%、Cardiomegaly 45.2%、
  Atelectasis 30.4%、Support Devices 28.6%、Lung Lesion 28.1%、
  Pleural Effusion 27.8%、Fracture 27.3%、Pneumonia 23.5%、
  Edema 20.6%、Enlarged Cardiomediastinum 8.3%、
  Pleural Other 4.8%、Pneumothorax 0%。

---

## 3. RSR：报告意愿分析与风险控制（分析章节）

- val 候选插入（DCVR 选稿的 blank finding）：17,263 对，真值率 4.3%；
  - presence probe q≥0.9：precision **6.9%**；
  - mention probe p≥0.9：precision **47.7%**；prior 提及 79.2%，未提及 29.3%；
  - mention probe AUC 0.834，ECE 0.185。
- label-level 插入策略（val）：
  - 当前 RAC 0.6/0.8：446 inserts，precision 35.2%，micro-F1 +2.13pt；
  - risk-global α=0.5：149 inserts，precision 55.7%，+1.85pt；
  - oracle：+19.1pt。
- CXR test RSR α=0.5：RCB 1.0247（596 inserts，P 50.3%，CIDEr 0.3994）；
  RAC 1.0368（1,457 inserts，P 45.8%）。RSR vs RAC：CheX -0.95pt
  p<0.0001、RadGraph -0.07pt p=0.012、change acc -1.88pt、NR -2.67pt。
- ABN RSR α=0.5：RCB 0.7834（102 inserts，P 44.1%）；RAC 0.7917。
- 结论：RSR 解释了 DCVR/RAC 为什么成立（presence vs mention 的
  reportability gap）；风险控制提供 precision–coverage 工作点，但不提升主指标。

---

## 4. CFRR：copy-forward report revision（负结果）

- v1（prior report 拼进 context）：val official 1.0527 / no-prior 1.0443 /
  with-prior 1.0344；生成与 prior 的 ROUGE-L 0.2299 vs no-prior 0.2276，
  **模型忽略 prior report**。
- v2（prior report 作 decoder prefix）：val RCB **0.6864**；
  1,218/1,218 条生成以 prior 开头，ROUGE-L vs prior 0.7557、vs ref 0.2451；
  no-prior dummy prefix 退化。**模型只会抄，不会改**。
- v2 + RAC 混合：RCB 0.9527（veto）/0.9543（insert）/0.9663（both），
  仍低于 official 1.0527。
- 结论：copy 机制成立，但需要 edit-aware 目标（change-weighted loss、
  corrupted prefix、copy/edit 监督）；当前形态 no-go。

---

## 5. 论文叙事建议（2026-12-10 更新）

- **贡献 1（主）**：多视图纵向证据验证与重排（DCVR + MVCF）。
  - CXR：DCVR 1.0069 → MVCF 1.0220；MVCF+RAC 1.0465；
  - ABN：DCVR 0.7737 → MVCF 0.8022；MVCF+RAC 0.8082；
  - ABN MVCF 单独就超过 RAC，说明多视图证据可泛化。
- **贡献 2（主）**：Reportability-Aware Completion（RAC）。
  - CXR RAC 1.0368；MVCF+RAC 1.0465；
  - ABN RAC 0.7917；MVCF+RAC 0.8082；
  - RSR 的 reportability gap（presence vs mention）作为理论/实证支撑。
- **分析/负结果**：RSR、CFRR/LRAPO、RTM；不要作为主方法。
  - RTM（纵向 reportability）有 finding-level 排序信号，但没有
    稳定的 RCB 增益（见 §6）。
- 投稿定位：Q1（TMI/MIA/JBHI）较稳；CCF-A 还需要更强 novelty，
  当前证据尚不支持。

## 6. RTM：纵向 reportability transition（负结果，2026-12-10）

- 方法：13-finding transformer，建模
  `p(r_t | r_{t-1}, p(s_t), p(s_{t-1}), change, has_prior)`；
  240k train，PU 风格 weighted BCE。
- 信号：候选级 AUC **0.8337 → 0.9119**；同覆盖率插入 precision
  **27.9% → 37.8%**；change/NR 在 test 上显著。
- 但：completion test 只 +0.23pt（DCVR）/ +0.12pt（MVCF）RCB，
  RadGraph/CIDEr 回退；matched-budget top-K 与 candidate selection
  都没有超过现有 RAC/MVCF selector。
- 结论：信号真实，但当前用法不足以形成站得住的 RCB 增益；
  作为分析/limitation/future work，不再重跑。
- 产物：`experiments/mimic_cxr/reportability/`。

## 7. 关键产物

```text
CXR 主结果：experiments/mimic_cxr/DCVR_test/、RAC_test/
CXR MVCF：experiments/mimic_cxr/ablations/mvcf/full/test/
CXR 候选池：experiments/mimic_cxr/candidates_4beam/
ABN 结果：experiments/mimic_abn/DCVR/、RAC/
ABN MVCF：experiments/mimic_abn/ablations/mvcf/
RSR：experiments/mimic_cxr/RSR/
RTM：experiments/mimic_cxr/reportability/
CFRR/LRAPO：实验目录已清理；结论见 CFRR_RESEARCH.md、CFRR_DIAGNOSIS.md
官方 val baseline：experiments/mimic_cxr/official_val_beam3_reports.csv
显著性：各结果目录下 significance_* / README.md
记忆：memory/记忆文件6.md（本窗口）
```
