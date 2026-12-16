# Reference configs

These YAML files document the hyperparameters and paths used during development.
The paths are absolute paths on the development server (`/home/sjx/work/project/PriorRG`,
`/srv/datasets/mimic_cxr`); update them for your environment before using.

| File | Source | Purpose |
|---|---|---|
| `cxr_stage1_official_eval.yaml` | `experiments/mimic_cxr/官方权重测试结果/stage1_pretraining/configs/` | Official CXR Stage 1 inference/eval config |
| `cxr_stage2_official_eval.yaml` | `experiments/mimic_cxr/官方权重测试结果/stage2_report_generation/configs/` | Official CXR Stage 2 inference config (4/beam generation baseline) |
| `abn_finetune_main.yaml` | `experiments/mimic_abn/report-generation-gpt2/finetune_20261203_223213/configs/` | ABN fine-tuning reference config (main, author `val_split='test'` protocol) |
| `abn_finetune_valselect.yaml` | `experiments/mimic_abn/report-generation-gpt2/finetune_20261214_valselect/configs/` | ABN val-selected exploratory run (not used in main results) |

Notes:

- `abn_finetune_main.yaml` has `val_split: test`, matching the author's protocol;
  the val-selected exploratory run gave lower test RCB and is not the main result.
- Stage 1/Stage 2 official eval configs are inference configs, not full training configs.
- The YAML files are **reference configs**; shell scripts in `local/scripts/` are the
  main executable entry points and expose the important arguments via environment variables.
