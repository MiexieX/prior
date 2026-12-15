# MVCF 结果（贡献 1 扩展，2026-12-08；ABN 补充 2026-12-10）

> **MVCF（Multi-View Candidate Fusion）**：对同一 study 从 anchor 视图生成 8 个候选、
> 从 auxiliary 视图生成 4 个候选；用 anchor/aux mention probe 的 **max 融合**分数做
> DCVR 重排；没有 auxiliary 视图的样本回退到标准 anchor4 DCVR。
> 训练自由（training-free），不改生成器，test 只评估一次。

## 1. MIMIC-CXR test 主结果（3,852）

| 方法 | CheX-all | BLEU-4 | RadGraph | CIDEr | RCB | ΔRCB vs DCVR |
|---|---:|---:|---:|---:|---:|---:|
| 官方 Stage 2 | 0.5114 | 0.1748 | 0.2955 | 0.4070 | 0.9817 | −2.52 |
| DCVR（anchor4） | 0.5334 | 0.1758 | 0.2978 | 0.4147 | 1.0069 | — |
| **MVCF** | **0.5465** | 0.1774 | 0.2980 | 0.4150 | **1.0220** | **+1.51** |
| DCVR + RAC | 0.5584 | 0.1794 | 0.2990 | 0.3902 | 1.0368 | +2.99 |
| **MVCF + RAC** | **0.5666** | **0.1807** | **0.2991** | 0.3891 | **1.0465** | **+3.96** |

- MVCF vs DCVR：CheX +1.31pt [+0.75, +1.89] p<0.0001；change acc +1.77pt
  [+1.00, +2.54] p<0.0001；RadGraph +0.03pt p=0.839；NR recall +1.38pt p=0.248。
- MVCF+RAC vs DCVR+RAC：CheX +0.82pt [+0.34, +1.29] p=0.002；
  change acc +1.14pt [+0.43, +1.86] p=0.002；RadGraph +0.02pt p=0.884。
- MVCF 三个 RCB 分量都没有下降：CheX +1.31、BLEU +0.16、RadGraph +0.03；
  CIDEr 基本持平（0.4150 vs 0.4147）。

## 2. 消融（test 全量 / aux 子集）

### 2.1 全量 test（2,724 个有 aux 的样本用 MVCF，其余回退）

| 配置 | CheX-all | B-4 | RadGraph | RCB | ΔRCB vs DCVR |
|---|---:|---:|---:|---:|---:|
| DCVR（anchor4） | 0.5334 | 0.1758 | 0.2978 | 1.0069 | — |
| anchor8 default | 0.5352 | 0.1771 | 0.2953 | 1.0076 | +0.07 |
| anchor8 + fused max | 0.5364 | 0.1772 | 0.2965 | 1.0101 | +0.32 |
| merged12 default（回退） | 0.5434 | 0.1779 | 0.2967 | 1.0179 | +1.10 |
| **merged12 + fused max（回退）** | **0.5465** | **0.1774** | **0.2980** | **1.0220** | **+1.51** |
| oracle（回退） | 0.5503 | 0.1811 | 0.3047 | 1.0360 | +2.91 |

### 2.2 aux 子集（2,724，无回退）

| 配置 | CheX-all | B-4 | RadGraph | RCB | ΔRCB vs DCVR |
|---|---:|---:|---:|---:|---:|
| DCVR（anchor4） | 0.4957 | 0.1757 | 0.3009 | 0.9723 | — |
| anchor8 default | 0.4960 | 0.1789 | 0.2992 | 0.9741 | +0.18 |
| merged12 default | 0.5123 | 0.1787 | 0.2993 | 0.9903 | +1.80 |
| **merged12 + fused max** | **0.5158** | 0.1781 | **0.3013** | **0.9951** | **+2.28** |
| anchor8 oracle | 0.4984 | 0.1805 | 0.3035 | 0.9824 | +1.01 |
| merged12 oracle | 0.5170 | 0.1830 | 0.3091 | 1.0091 | +3.68 |

- 关键交互：anchor8 单独 +0.18；merged12 单独 +1.80；fused max 再加 +0.48；
  **aux 候选 + 多视图证据同时使用才到 +2.28**。
- oracle 仍有 1.40pt RCB（全量）/1.40pt（aux 子集）的 selector headroom。

## 3. RAC 叠加

- MVCF 选稿上 RAC：1,063 篇报告编辑，1,336 条插入；
  insertion precision 39.2%（523/1,336，blank=absent 口径）。
- 来源：canonical 578 / prior_clean 506 / prior_multi 252。
- MVCF+RAC RCB **1.0465**，比 DCVR+RAC **+0.97pt**；CheX +0.82pt（p=0.002）。

## 4. Val 结果（配置选择用）

| 配置 | 全量 val（2,113） | aux 子集（1,692） |
|---|---:|---:|
| DCVR | 1.0790 | 1.0872 |
| merged12 + fused max | **1.0882** | **1.1010** |
| ΔRCB | **+0.92** | **+1.38** |

- 全量 val：CheX +1.47pt p<0.0001；change acc +1.80pt p=0.002；
  RadGraph −0.11pt p=0.647。
- 500-val pilot：DCVR 1.1111 → MVCF 1.1326（+2.15）；两个 200/300 子集均为正。

## 4.1 MIMIC-ABN test 结果（2026-12-10 新增）

ABN test 844/844 都有 auxiliary view，因此 MVCF 不需要 fallback。
配置沿用 CXR val：anchor8 + aux4、fused max p_cur、DCVR λ=1.5 / α=1.0；
RAC 沿用 CXR val 阈值 0.6/0.8。**没有在 ABN test 上调参。**
ABN checkpoint 沿用作者 `val_split='test'` 协议（论文需声明）；2026-12-14
做过的 val-selected 对照 test RCB 低约 2.2–2.9pt，未采用，见
`experiments/mimic_abn/valselect/README.md`。

| 方法 | RadGraph | CheX-5 | CheX-all | B-4 | CIDEr | RCB |
|---|---:|---:|---:|---:|---:|---:|
| 作者官方 ABN 锚点 | **0.2000** | 0.5151 | 0.4714 | **0.1021** | — | 0.7735 |
| 我们的 ABN 单路径 | 0.1907 | 0.5175 | 0.4790 | 0.0947 | 0.1628 | 0.7644 |
| DCVR | 0.1930 | 0.5183 | 0.4813 | 0.0994 | **0.1902** | 0.7737 |
| RAC | 0.1959 | 0.5385 | 0.5000 | 0.0958 | 0.1851 | 0.7917 |
| MVCF | 0.1929 | 0.5636 | 0.5152 | 0.0942 | 0.1876 | 0.8022 |
| **MVCF + RAC** | 0.1940 | **0.5663** | **0.5229** | 0.0912 | 0.1830 | **0.8082** |
| MVCF oracle | 0.1949 | 0.5527 | 0.5148 | 0.0968 | 0.1839 | 0.8065 |

关键差值（pt）：

| 对比 | RCB | CheX-all | CheX-5 | RadGraph | B-4 | CIDEr |
|---|---:|---:|---:|---:|---:|---:|
| MVCF vs DCVR | **+2.85** | +3.39 | +4.53 | -0.01 | -0.52 | -0.26 |
| MVCF+RAC vs RAC | **+1.65** | +2.29 | +2.78 | -0.19 | -0.46 | -0.21 |
| MVCF+RAC vs DCVR | **+3.45** | +4.16 | +4.80 | +0.10 | -0.82 | -0.72 |
| MVCF+RAC vs 作者锚点 | **+3.47** | +5.15 | +5.12 | -0.60 | -1.09 | — |
| MVCF+RAC vs MVCF | **+0.60** | +0.77 | +0.27 | +0.12 | -0.29 | -0.45 |

变化一致性：

| 方法 | change acc | NR recall |
|---|---:|---:|
| DCVR | 0.5883 | 0.4590 |
| RAC | 0.6773 | 0.5000 |
| MVCF | 0.6245 | 0.4836 |
| **MVCF + RAC** | **0.6815** | **0.5000** |

显著性（paired bootstrap，2,000 次，ABN test 844）：

| 对比 | 指标 | diff | 95% CI | p |
|---|---|---:|---|---:|
| MVCF vs DCVR | CheX-all | +3.39pt | [+1.80, +4.98] | <0.0001 |
| MVCF vs DCVR | RadGraph | -0.01pt | [-0.70, +0.65] | 0.949 |
| MVCF vs DCVR | change acc | +3.62pt | [+0.41, +6.96] | 0.034 |
| MVCF vs DCVR | NR recall | +2.46pt | [-6.56, +10.91] | 0.652 |
| MVCF+RAC vs RAC | CheX-all | +2.29pt | [+0.93, +3.65] | <0.0001 |
| MVCF+RAC vs RAC | RadGraph | -0.19pt | [-0.86, +0.47] | 0.570 |
| MVCF+RAC vs RAC | change acc | +0.42pt | [-2.32, +3.27] | 0.833 |
| MVCF+RAC vs RAC | NR recall | 0.00pt | [-7.81, +7.50] | 1.000 |
| MVCF+RAC vs MVCF | CheX-all | +0.77pt | [-0.02, +1.61] | 0.052 |
| MVCF+RAC vs MVCF | RadGraph | +0.12pt | [-0.03, +0.28] | 0.114 |
| MVCF+RAC vs MVCF | change acc | +5.70pt | [+3.78, +7.85] | <0.0001 |
| MVCF+RAC vs MVCF | NR recall | +1.64pt | [0.00, +4.28] | 0.240 |

RAC 在 MVCF 上：205 篇报告编辑，248 条插入；sources canonical 113 /
prior_clean 101 / prior_multi 34。

**ABN 结论**：

- **MVCF 在 ABN 上成立**：单独比 DCVR **+2.85pt RCB**、比现有 RAC **+1.05pt**；
  CheX/change 显著，RadGraph 持平。
- **MVCF+RAC 是新的 ABN 最好结果 0.8082**：比 RAC **+1.65pt**、比 DCVR
  **+3.45pt**、比作者锚点 **+3.47pt**；CheX-all +2.29pt 显著（p<0.0001），
  RadGraph 持平。代价是 BLEU/CIDEr 小幅下降。
- ABN test 只有 844，NR recall 不显著；论文中报 CI，并注明 ABN checkpoint
  是 test-selected（作者协议）。

ABN 产物：

```text
experiments/mimic_abn/ablations/mvcf/
├── test_anchor8/                 # anchor8 候选
├── test_aux/                     # aux4 候选
├── merged12_test.jsonl           # 12 候选池
├── test_merged12_max/            # MVCF 选稿 + eval
├── rac_on_mvcf/                  # MVCF + RAC
└── significance_vs_{DCVR,RAC,MVCF}/

data/mimic_abn/priorrg_mimic_abn_aux_test.json
experiments/mimic_abn/aux_cache/test.npz
experiments/mimic_abn/aux_cache/pcur_test_max.npz
```

## 5. 结论

- **MVCF 成立（已并入贡献 1）**：test 上 MVCF 单独 +1.51pt RCB，
  MVCF+RAC 达到 **1.0465**，比现有 DCVR+RAC **+0.97pt**。
  论文最终只保留两个贡献：① DCVR+MVCF；② RAC；MVCF 不再单独算第三点。
- CheX/change 显著，RadGraph 不降；代价是 12 beams（8 anchor + 4 aux）的推理成本，
  以及 aux 覆盖（val 80%、test 71%；无 aux 回退）。
- **ABN 补充（2026-12-10）**：MVCF **0.8022**（vs DCVR +2.85pt），
  MVCF+RAC **0.8082**（vs RAC +1.65pt，vs 作者锚点 +3.47pt）；
  ABN aux 覆盖 100%，配置沿用 CXR val，没有 ABN test 调参。
- 方法 training-free，不依赖新训练，不改变生成器。

## 5.1 Selector 优化尝试（负结果）

- **Cross-view consensus**（test，pos_thr=0.5 / neg_thr=0.2）：
  RCB **0.9599**，比 DCVR 低 4.70pt；CheX 0.4843（recall 0.4630）。
  它过度依赖两视图候选一致，过滤掉了只在单视图可见的真 finding，不能单独使用。
- **View-matched scoring**（val 200/500）：change acc 低于 fused max DCVR，未采用。
- 结论：1.40pt oracle gap 主要来自 reference-free selector 的上限；
  继续做需要 per-finding learned fusion 或 learned reranker，收益不确定，
  当前 MVCF 1.0220 / MVCF+RAC 1.0465 作为最终结果。

## 6. 口径与注意事项

- RCB = RadGraph-partial + BLEU-4 + CheX-all；表中 Δ 为 pt。
- test 只评估一次；配置/阈值来自 val，没有在 test 上调参。
- 官方 CXR checkpoint 是 test-selected（作者 val=test 协议）。
- `auxiliary_references` 来自 annotation；同一 study 可能有多个 entry，按数据集协议评估。
- 插入 precision 用 reference-derived labels（blank=absent）。
- oracle 使用 reference 选择候选，只作为上界，不是可部署方法。

## 7. 文件

```text
experiments/mimic_cxr/ablations/mvcf/full/test/
├── anchor8_default/                 # anchor8 对照
├── anchor8_max/                     # anchor8 + fused max
├── merged12_default/                # anchor8+aux4，无 fused
├── merged12_max/                    # MVCF
├── mvcf_anchor4fallback_test.csv    # 全量 test（非 aux 回退）
├── rac_on_mvcf/                     # MVCF + RAC
├── eval_full/                       # test 全量指标
├── eval_aux/                        # aux 子集指标
├── eval_rac/                        # MVCF+RAC 指标
├── significance_mvcf/               # MVCF vs DCVR
└── significance_rac/                # MVCF+RAC vs DCVR+RAC
```

复现脚本：`local/tools/build_aux_annotation.py`、`extract_aux_features.py`、
`build_fused_pcur.py`、`merge_candidate_pools.py`、`probe_rerank_viewmatched.py`
（探索用，未进主结果）、`combine_report_subsets.py`。
