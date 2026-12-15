# DCVR / RAC 消融表

> 自动生成，数据来源见文末。RCB = RadGraph-partial + BLEU-4 + CheX-all；pt = 百分点（×100）。

## 表 A0：DCVR / RAC 2×2 消融（MIMIC-CXR test，3,852）

| Setting | DCVR | RAC | CheX-all | BLEU-4 | RadGraph | CIDEr | RCB | ΔRCB vs official |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| Official | ✗ | ✗ | 0.5114 | 0.1748 | 0.2955 | 0.4070 | 0.9817 | +0.00 |
| Official + DCVR | ✓ | ✗ | 0.5334 | 0.1758 | 0.2978 | 0.4147 | 1.0069 | +2.53 |
| Official + RAC | ✗ | ✓ | 0.5477 | 0.1793 | 0.2971 | 0.3708 | 1.0241 | +4.24 |
| Official + DCVR + RAC | ✓ | ✓ | 0.5584 | 0.1794 | 0.2990 | 0.3902 | 1.0368 | +5.51 |

### 贡献分解（pt）

| Comparison | ΔCheX-all | ΔBLEU-4 | ΔRadGraph | ΔRCB |
|---|---:|---:|---:|---:|
| DCVR alone（official → +DCVR） | +2.20 | +0.10 | +0.23 | +2.53 |
| RAC alone（official → +RAC） | +3.62 | +0.45 | +0.17 | +4.24 |
| DCVR + RAC（official → +DCVR+RAC） | +4.69 | +0.47 | +0.35 | +5.51 |
| RAC on top of DCVR（+DCVR → +DCVR+RAC） | +2.50 | +0.37 | +0.12 | +2.98 |
| DCVR on top of RAC（+RAC → +DCVR+RAC） | +1.07 | +0.02 | +0.18 | +1.27 |

- 可加性：DCVR alone +2.53 + RAC alone +4.24 = +6.77pt；实际 +5.51pt，重叠约 1.26pt。两者修复的错误有重叠，不是简单相加。

## 表 A1：DCVR 组件消融（MIMIC-CXR test，3,852）

| 方法 | RadGraph | CheX-5 | CheX-all | BLEU-4 | CIDEr | RCB | ΔRCB vs official | Change acc | NR recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| candidate0（单 beam） | 0.2951 | 0.5638 | 0.5121 | 0.1752 | 0.4177 | 0.9823 | +0.06 | 0.6380 | 0.4415 |
| C consensus rerank | 0.2954 | 0.5741 | 0.5226 | 0.1759 | 0.4180 | 0.9940 | +1.23 | 0.6446 | 0.4501 |
| DCVR α=0（去 change 权重） | 0.2978 | 0.5845 | 0.5342 | 0.1758 | 0.4140 | 1.0078 | +2.62 | 0.6716 | 0.4596 |
| **DCVR full（λ=1.5, α=1.0）** | 0.2978 | 0.5832 | 0.5334 | 0.1758 | 0.4147 | 1.0069 | +2.53 | 0.6703 | 0.4639 |
| 4-candidate oracle | 0.3007 | 0.5831 | 0.5315 | 0.1772 | 0.4286 | 1.0094 | +2.78 | 0.6984 | 0.5146 |

- α=0 在 test RCB 上略高 0.09pt，但 α=1 的 NR recall 高 0.43pt；α 由 val 选出，test 只评估一次。
- oracle 是 4 候选池上限，只比 DCVR full 高 0.25pt RCB。

## 表 A2：RAC 组件消融（MIMIC-CXR val，2,113）

| 配置 | Edited | Removed | Inserted | CheX P | CheX R | CheX F1 | BLEU-4 | CIDEr | RCB | ΔRCB vs DCVR | Insert P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DCVR（no RAC） | 0 | 0 | 0 | 0.5233 | 0.5240 | 0.5237 | 0.2038 | 0.6395 | 1.0790 | +0.00 | — |
| + insert（full） | 315 | 0 | 383 | 0.5231 | 0.5675 | 0.5444 | 0.2062 | 0.6270 | 1.1038 | +2.48 | 35.2 |
| + insert（prior-only） | 173 | 0 | 200 | 0.5217 | 0.5446 | 0.5329 | 0.2053 | 0.6252 | 1.0906 | +1.16 | 41.0 |
| + insert（no verify） | 388 | 0 | 496 | 0.5200 | 0.5754 | 0.5463 | 0.2068 | 0.6192 | 1.1066 | +2.76 | 35.9 |
| + insert（high-precision） | 144 | 0 | 160 | 0.5256 | 0.5444 | 0.5348 | 0.2050 | 0.6286 | 1.0925 | +1.35 | 49.4 |
| + veto only | 568 | 659 | 0 | 0.5463 | 0.4785 | 0.5102 | 0.1944 | 0.5780 | 1.0480 | -3.09 | — |
| + veto + insert | 763 | 659 | 382 | 0.5469 | 0.5232 | 0.5348 | 0.1974 | 0.5704 | 1.0777 | -0.13 | 36.9 |

- RAC 阈值 t_prior=0.6 / t_image=0.8，来自 val；high-precision 用 0.7/0.9。
- no-verify 的 RCB 最高（1.1066），但编辑量更大（496 vs 383）；full 的 verify-after-edit 主要改善 CIDEr（0.6270 vs 0.6192），val 上 precision 几乎不变（35.2% vs 35.9%）。
- high-precision precision 最高（49.4%），但 RCB 低于 full（1.0925 vs 1.1038）。
- veto / both 是负结果：整句删除会造成 collateral damage；主方法只用 insert。
- Insert P = 被接受插入中 reference 为正的比例（blank=absent 口径）。

## 表 A3：附加 base —— RAC 在 C consensus 上（MIMIC-CXR test，3,852）

| Base report | +RAC | CheX P | CheX R | CheX F1 | BLEU-4 | RadGraph | RCB | ΔRCB vs base | Inserts | Insert P |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C consensus | no | 0.5477 | 0.4997 | 0.5226 | 0.1759 | 0.2954 | 0.9940 | — | 0 | — |
| C consensus | yes | 0.5404 | 0.5650 | 0.5524 | 0.1798 | 0.2965 | 1.0288 | +3.48 | 1577 | 41.5 |

- C consensus 上的 RAC 使用与 DCVR+RAC 完全相同的 val 阈值，没有在 test 重调。
- Official / DCVR 的对应行见 A0；C consensus + RAC 仍有 +3.48pt RCB，说明 RAC 不依赖 DCVR 的选稿。

## 表 A4：MIMIC-ABN（test，844）

| 方法 | RadGraph | CheX-5 | CheX-all | BLEU-4 | CIDEr | RCB | ΔRCB vs candidate0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| candidate0 | 0.1918 | 0.5171 | 0.4732 | 0.0996 | 0.1752 | 0.7646 | +0.00 |
| DCVR | 0.1930 | 0.5183 | 0.4813 | 0.0994 | 0.1902 | 0.7737 | +0.91 |
| **DCVR + RAC** | 0.1959 | 0.5385 | 0.5000 | 0.0958 | 0.1851 | 0.7917 | +2.71 |

- ABN checkpoint 是 test-selected（复刻作者 val_split='test' 协议）。

## 关键结论

1. **DCVR**：相对 official 提升 +2.53pt RCB；α=0 与 α=1 只差 0.09pt，但 α=1 的 NR recall 更高；4-candidate oracle 只比 DCVR 高 0.25pt，说明选择端的 headroom 已经很小。
2. **RAC**：insert full 在 val 上 +2.48pt RCB；prior-only +1.16pt；no-verify RCB 最高（1.1066）但编辑量更大；high-precision precision 最高（49.4%）但 RCB 低于 full。veto-only（-3.09pt）和 both（-0.13pt）都是负结果，原因是整句删除的 collateral damage。
3. **2×2 组合**：DCVR alone +2.53pt，RAC alone +4.24pt，DCVR+RAC +5.51pt；RAC on top of DCVR +2.98pt，DCVR on top of RAC +1.27pt。两者不是简单相加（2.53+4.24=6.77，实际 5.51，重叠约 1.26pt）。
4. **ABN**：DCVR +0.91pt RCB，RAC 再 +2.71pt；趋势与 CXR 一致。
5. **对第三个创新点的含义**：veto 的 label-level precision 收益被文本级 realization 吃掉；下一步应做 claim-level rewrite + verified realization，而不是再加阈值/reranker。

## 数据来源

- DCVR test：`experiments/mimic_cxr/DCVR_test/scores.json`、`README.md`
- RAC test：`experiments/mimic_cxr/RAC_test/scores.json`、`logged_precision/insertions.csv`
- RAC val：`experiments/mimic_cxr/RAC_val/`、`experiments/mimic_cxr/ablations/val/`
- RAC base transfer：`experiments/mimic_cxr/ablations/test/rac_official`、`rac_consensus`
- ABN：`experiments/mimic_abn/DCVR/eval{,_candidate0}/scores.json`、`experiments/mimic_abn/RAC/scores.json`

## 口径

- RCB = RadGraph-partial + BLEU-4 + CheX-all。
- pt = 百分点；表中 Δ 已是 pt。
- CheX 的 blank 按 absent 处理（与 F1CheXbert 指标一致）。
- DCVR 的 λ/α、RAC 阈值都来自 val；test 只做固定配置评估。
- 官方 CXR / ABN checkpoint 都是 test-selected（作者协议）。
