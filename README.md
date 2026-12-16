# PriorRG reproduction code and configs

Code and reference configs for the inference-time longitudinal chest X-ray report
framework:

- **DCVR**: Decoupled Clinical-state Verification & Reranking
- **MVCF**: Multi-View Candidate Fusion
- **RAC**: Reportability-Aware Completion

This repository is intentionally **code/config only**. Datasets, checkpoints,
experiment outputs, result tables, and personal notes are not included.

## Contents

- `local/`: code (models, tools, scripts, requirements, setup notes)
  - `local/SETUP_LOCAL.md`: environment/data/checkpoint setup
  - `local/scripts/`: training/inference/rebuild launchers
  - `local/tools/`: DCVR / MVCF / RAC / evaluation tools
- `configs/`: reference YAML configs (paths are from the development server;
  edit `ann_path`, `images_dir`, checkpoint/run paths for your environment)
- `REPRODUCE.md`: key commands for reproducing CXR and ABN DCVR/RAC/MVCF

## Quick start

1. Clone/obtain the original PriorRG repository (author code: `models/`, `tools/`,
   `main_github.py`, etc.) and place `local/` inside its root:
   ```text
   PriorRG/
   ├── main_github.py, models/, tools/, ...   # original author code
   ├── data/, checkpoints/                     # datasets/weights (not included)
   └── local/                                  # this repo's local/
   ```
2. Create the environment:
   ```bash
   conda create -n priorrg python=3.10.13 -y
   conda activate priorrg
   pip install -r local/requirements.txt
   ```
3. Read `local/SETUP_LOCAL.md` and `REPRODUCE.md`.
4. For metrics, run with `HF_HUB_OFFLINE=1` if models are cached locally.
   The scripts default to physical GPU 2; override `CUDA_VISIBLE_DEVICES` if needed.

## Configs

See `configs/README.md` for the reference YAMLs:

- `cxr_stage1_official_eval.yaml`
- `cxr_stage2_official_eval.yaml`
- `abn_finetune_main.yaml` (author `val_split='test'` protocol)
- `abn_finetune_valselect.yaml` (val-selected exploratory; not used in main results)

## Method hyperparameters (main results)

- **DCVR**: 240k-train 13-finding current/prior probes; analytic transition;
  change-weighted precision + coverage; λ=1.5, α=1.0 (selected on CXR val).
- **MVCF**: anchor 8 + auxiliary 4 candidates; fused max anchor/aux mention
  evidence; fallback to anchor4 if no auxiliary view.
- **RAC**: mention-supervised probe; insert thresholds t_prior=0.6,
  t_image=0.8; prior-clean / prior-multi / canonical sentence sources;
  CheXbert verify-after-edit; insert only.
- **Metrics**: BLEU-1..4, METEOR, ROUGE-L, CIDEr, CheXbert P/R/F1 (14-finding
  micro / CheX-5), RadGraph partial; RCB = RadGraph + BLEU-4 + CheX-all.
