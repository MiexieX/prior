# Reproduction guide

This guide lists the main commands used for the MIMIC-CXR and MIMIC-ABN results.
It assumes `local/` is placed inside the original PriorRG project root and that the
author code (`main_github.py`, `models/`, `tools/`, etc.) is present there.

```bash
cd /path/to/PriorRG
conda activate priorrg
export CUDA_VISIBLE_DEVICES=2
export HF_HUB_OFFLINE=1          # for local metric models / cached HF weights
```

`local/scripts/_common.sh` activates the `priorrg` environment and sets defaults:
`DATA_DIR=/srv/datasets/mimic_cxr`, `CKPT_DIR=$ROOT/checkpoints`,
`num_workers=6`, `GRAD_ACCUM=2`. Override `DATA_DIR` / `CKPT_DIR` if needed.

Required assets (not included in this repo):

- annotations:
  - `data/mimic_cxr/priorrg_mimic_cxr_annotation.json`
  - `data/mimic_abn/priorrg_mimic_abn_annotation.json`
  - `data/mimic_cxr/view-positions-dict-mimic.json`
- images: `/srv/datasets/mimic_cxr/images` (or `DATA_DIR/images`)
- sectioned reports: `/srv/datasets/mimic_cxr/mimic_cxr_sectioned.csv`
- metric models: `checkpoints/chexbert.pth`, `checkpoints/radgraph/`
- encoders: `checkpoints/microsoft/rad-dino/`, `checkpoints/microsoft/BiomedVLP-CXR-BERT-specialized/`,
  `checkpoints/distilbert/distilgpt2/`, `checkpoints/google-bert/bert-base-uncased/`
- PriorRG weights:
  - Stage 1: `checkpoints/priorrg/mimic-cxr/pretraining/checkpoint/best_model.ckpt`
  - Stage 2: `checkpoints/priorrg/mimic-cxr/report-generation-gpt2/checkpoint/best_model.ckpt`

---

## 1. MIMIC-CXR

### 1.1 Candidate pool (4-beam) from official Stage 2

```bash
python local/tools/rerank_pilot.py \
  --ann_path data/mimic_cxr/priorrg_mimic_cxr_annotation.json --split test \
  --ckpt_path checkpoints/priorrg/mimic-cxr/report-generation-gpt2/checkpoint/best_model.ckpt \
  --out_dir experiments/mimic_cxr/candidates_4beam \
  --num_candidates 4 --num_beams 4 --max_length 100 \
  --baseline_csv "" --skip_metrics
```

`rerank_pilot.py` writes `rerank_details.jsonl`; the rebuild script expects it under
the name `candidate_pool.jsonl`:

```bash
cp experiments/mimic_cxr/candidates_4beam/rerank_details.jsonl \
   experiments/mimic_cxr/candidates_4beam/candidate_pool.jsonl
```

### 1.2 Probes + DCVR + RAC

The resumable script builds change labels, extracts rad-dino features (240k train +
test in shards), trains `probe_verify` (DCVR presence) and `probe_mention` (RAC), then
runs DCVR selection and RAC:

```bash
bash local/scripts/rebuild_mimic_cxr.sh
```

Equivalent individual steps:

```bash
# change labels
python local/tools/build_change_labels.py \
  --ann_path data/mimic_cxr/priorrg_mimic_cxr_annotation.json \
  --output experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json \
  --sectioned_csv /srv/datasets/mimic_cxr/mimic_cxr_sectioned.csv --splits train val test

# features (test/val; train in 5 shards of 60k, then merge)
python local/tools/change_probe_verifier.py extract \
  --ann_path data/mimic_cxr/priorrg_mimic_cxr_annotation.json \
  --images_dir /srv/datasets/mimic_cxr/images \
  --cache_dir experiments/mimic_cxr/probes_240k/cache \
  --splits test --batch_size 32 --num_workers 6 --device cuda

# DCVR selection (λ=1.5, α=1.0 from CXR val)
python local/tools/probe_rerank_select.py \
  --candidates_jsonl experiments/mimic_cxr/candidates_4beam/candidate_pool.jsonl \
  --ann_path data/mimic_cxr/priorrg_mimic_cxr_annotation.json \
  --label_path experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json \
  --cache_dir experiments/mimic_cxr/probes_240k/cache --cache_split test --labels_key test \
  --probe_dir experiments/mimic_cxr/probes_240k/probe_verify \
  --transition analytic --lam 1.5 --alpha 1.0 \
  --out_dir experiments/mimic_cxr/DCVR_test --skip_metrics

# RAC completion (mentions probe; thresholds 0.6 / 0.8 from CXR val)
python local/tools/reconcile_reports.py \
  --reports_csv experiments/mimic_cxr/DCVR_test/probe_change_composite_reports.csv \
  --ann_path data/mimic_cxr/priorrg_mimic_cxr_annotation.json --split test \
  --cache_dir experiments/mimic_cxr/probes_240k/cache \
  --probe_path experiments/mimic_cxr/probes_240k/probe_mention/probes.pt \
  --t_insert_prior 0.6 --t_insert_image 0.8 --modes insert \
  --out_dir experiments/mimic_cxr/RAC_test --device cuda --batch_size 64
```

### 1.3 MVCF (CXR)

```bash
# auxiliary-view annotation + rad-dino features
python local/tools/build_aux_annotation.py \
  --ann_path data/mimic_cxr/priorrg_mimic_cxr_annotation.json \
  --out_path data/mimic_cxr/priorrg_mimic_cxr_aux_test_full.json --splits test
python local/tools/extract_aux_features.py \
  --ann_path data/mimic_cxr/priorrg_mimic_cxr_annotation.json \
  --split test --out_dir experiments/mimic_cxr/aux_cache --batch_size 32

# fused anchor/aux mention evidence (max)
python local/tools/build_fused_pcur.py \
  --cache_dir experiments/mimic_cxr/probes_240k/cache \
  --aux_npz experiments/mimic_cxr/aux_cache/test.npz \
  --probe_path experiments/mimic_cxr/probes_240k/probe_mention/probes.pt \
  --split test --fusion max --out experiments/mimic_cxr/aux_cache/pcur_test_max.npz

# anchor8 + aux4 candidates (official Stage 2)
python local/tools/rerank_pilot.py \
  --ann_path data/mimic_cxr/priorrg_mimic_cxr_annotation.json --split test \
  --ckpt_path checkpoints/priorrg/mimic-cxr/report-generation-gpt2/checkpoint/best_model.ckpt \
  --out_dir experiments/mimic_cxr/ablations/mvcf/full/test_anchor8 \
  --num_candidates 8 --num_beams 8 --max_length 100 --baseline_csv "" --skip_metrics
python local/tools/rerank_pilot.py \
  --ann_path data/mimic_cxr/priorrg_mimic_cxr_aux_test_full.json --split aux_test \
  --ckpt_path checkpoints/priorrg/mimic-cxr/report-generation-gpt2/checkpoint/best_model.ckpt \
  --out_dir experiments/mimic_cxr/ablations/mvcf/full/test_aux \
  --num_candidates 4 --num_beams 4 --max_length 100 --baseline_csv "" --skip_metrics

# merge + DCVR selection with fused max p_cur
python local/tools/merge_candidate_pools.py \
  --anchor_jsonl experiments/mimic_cxr/ablations/mvcf/full/test_anchor8/rerank_details.jsonl \
  --aux_jsonl experiments/mimic_cxr/ablations/mvcf/full/test_aux/rerank_details.jsonl \
  --out_jsonl experiments/mimic_cxr/ablations/mvcf/full/test/merged12_test.jsonl
python local/tools/probe_rerank_select.py \
  --candidates_jsonl experiments/mimic_cxr/ablations/mvcf/full/test/merged12_test.jsonl \
  --ann_path data/mimic_cxr/priorrg_mimic_cxr_annotation.json \
  --label_path experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json \
  --cache_dir experiments/mimic_cxr/probes_240k/cache --cache_split test --labels_key test \
  --probe_dir experiments/mimic_cxr/probes_240k/probe_verify \
  --transition analytic --lam 1.5 --alpha 1.0 \
  --pcur_npz experiments/mimic_cxr/aux_cache/pcur_test_max.npz \
  --out_dir experiments/mimic_cxr/ablations/mvcf/full/test/merged12_max --skip_metrics
```

No-aux fallback is handled by `combine_report_subsets.py` with the anchor4 DCVR
selection as base. RAC on MVCF uses the same `reconcile_reports.py` command with
`--reports_csv` pointing to the MVCF selected reports.

### 1.4 Evaluation / significance

```bash
python local/tools/eval_reports_csv.py \
  --reports_csv <selected_reports.csv> --out_dir <eval_dir>
python local/tools/significance_bootstrap.py \
  --base_csv <base.csv> --mine_csv <mine.csv> \
  --label_path experiments/mimic_cxr/probes_240k/labels/priorrg_change_labels.json \
  --split test --out_dir <significance_dir> --n_boot 2000
```

---

## 2. MIMIC-ABN

### 2.1 Fine-tune from official CXR Stage 2

Main reference config: `configs/abn_finetune_main.yaml`.
The author protocol uses `VAL_SPLIT=test` (ABN checkpoint is test-selected); a normal
val-selected run (`VAL_SPLIT=val`) is supported and was explored separately
(`configs/abn_finetune_valselect.yaml`), but is not the main result.

```bash
RUN_DIR=$PWD/experiments/mimic_abn/report-generation-gpt2/finetune_valselect \
PRETRAIN_CKPT=$PWD/checkpoints/priorrg/mimic-cxr/report-generation-gpt2/checkpoint/best_model.ckpt \
VAL_SPLIT=test EPOCHS=30 BATCH_SIZE=16 GRAD_ACCUM=2 PT_LR=5e-6 FT_LR=5e-6 \
bash local/scripts/mimic-abn-report-generation-finetune.sh
```

### 2.2 Candidate pool, probes, DCVR, RAC

```bash
# 4-beam candidates with the fine-tuned ABN checkpoint
python local/tools/rerank_pilot.py \
  --ann_path data/mimic_abn/priorrg_mimic_abn_annotation.json --split test \
  --ckpt_path <ABN_CKPT> \
  --out_dir experiments/mimic_abn/candidates \
  --num_candidates 4 --num_beams 4 --max_length 100 --baseline_csv "" --skip_metrics
cp experiments/mimic_abn/candidates/rerank_details.jsonl \
   experiments/mimic_abn/candidates/candidate_pool.jsonl

# ABN probes (trained on ABN train) + DCVR + RAC
bash local/scripts/rebuild_mimic_abn.sh
```

### 2.3 MVCF (ABN)

All 844 ABN test studies have auxiliary views, so no fallback is needed.

```bash
python local/tools/build_aux_annotation.py \
  --ann_path data/mimic_abn/priorrg_mimic_abn_annotation.json \
  --out_path data/mimic_abn/priorrg_mimic_abn_aux_test.json --splits test
python local/tools/extract_aux_features.py \
  --ann_path data/mimic_abn/priorrg_mimic_abn_annotation.json \
  --split test --out_dir experiments/mimic_abn/aux_cache --batch_size 32
python local/tools/build_fused_pcur.py \
  --cache_dir experiments/mimic_abn/probes/cache_abn \
  --aux_npz experiments/mimic_abn/aux_cache/test.npz \
  --probe_path experiments/mimic_abn/probes/probe_mention/probes.pt \
  --split test --fusion max --out experiments/mimic_abn/aux_cache/pcur_test_max.npz

python local/tools/rerank_pilot.py \
  --ann_path data/mimic_abn/priorrg_mimic_abn_annotation.json --split test \
  --ckpt_path <ABN_CKPT> \
  --out_dir experiments/mimic_abn/ablations/mvcf/test_anchor8 \
  --num_candidates 8 --num_beams 8 --max_length 100 --baseline_csv "" --skip_metrics
python local/tools/rerank_pilot.py \
  --ann_path data/mimic_abn/priorrg_mimic_abn_aux_test.json --split aux_test \
  --ckpt_path <ABN_CKPT> \
  --out_dir experiments/mimic_abn/ablations/mvcf/test_aux \
  --num_candidates 4 --num_beams 4 --max_length 100 --baseline_csv "" --skip_metrics

python local/tools/merge_candidate_pools.py \
  --anchor_jsonl experiments/mimic_abn/ablations/mvcf/test_anchor8/rerank_details.jsonl \
  --aux_jsonl experiments/mimic_abn/ablations/mvcf/test_aux/rerank_details.jsonl \
  --out_jsonl experiments/mimic_abn/ablations/mvcf/merged12_test.jsonl
python local/tools/probe_rerank_select.py \
  --candidates_jsonl experiments/mimic_abn/ablations/mvcf/merged12_test.jsonl \
  --ann_path data/mimic_abn/priorrg_mimic_abn_annotation.json \
  --label_path experiments/mimic_abn/probes/labels/priorrg_abn_change_labels.json \
  --cache_dir experiments/mimic_abn/probes/cache_abn --cache_split test --labels_key test \
  --probe_dir experiments/mimic_abn/probes/probe_verify \
  --transition analytic --lam 1.5 --alpha 1.0 \
  --pcur_npz experiments/mimic_abn/aux_cache/pcur_test_max.npz \
  --out_dir experiments/mimic_abn/ablations/mvcf/test_merged12_max --skip_metrics
```

RAC on the MVCF selected reports uses the CXR-val thresholds 0.6/0.8 and the ABN
mention probe (`local/tools/reconcile_reports.py --split test ...`).
