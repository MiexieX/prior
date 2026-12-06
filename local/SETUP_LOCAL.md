# PriorRG 本机配置说明

仓库根目录保留作者原始代码，不做任何源码修改。我们自己的可运行版本完整拷贝在 `local/`，后续所有源码改动只在 `local/` 内进行。

## 目录结构

```text
PriorRG/
├── models/ tools/ main_github.py ...   # 作者原始版本，保持不动
├── data/                               # 只放 annotation，不放图片
│   ├── mimic_cxr/
│   │   ├── priorrg_mimic_cxr_annotation.json
│   │   └── view-positions-dict-mimic.json
│   └── mimic_abn/
│       └── priorrg_mimic_abn_annotation.json
├── checkpoints/                        # 模型/权重
├── experiments/                        # 以后所有实验输出（脚本自动创建）
├── local/                              # 我们的版本
│   ├── models/ tools/ main_*.py        # 从根目录完整拷贝，修改在此进行
│   ├── requirements.txt                # 补充过缺失依赖的版本
│   ├── scripts/                        # 本地启动脚本
│   └── SETUP_LOCAL.md                  # 本文件
├── data-demo/ script_github/ ...       # 作者原始文件，保持不动
└── .gitignore
```

图片不复制、不做软链接，所有脚本直接使用 `/srv/datasets/mimic_cxr/images`。

## 1. 环境

- conda 环境：`priorrg`（Python **3.10.13**）
- README 中的 Python 3.9 与 `Pillow==12.0.0`（要求 Python >= 3.10）冲突，因此用 3.10。
- 根目录 `requirements.txt` 保持作者原样；我们补充过的依赖在 `local/requirements.txt`：
  - `setuptools<81`（`lightning_fabric 2.3` 仍依赖 `pkg_resources`）
  - `scikit-learn==1.6.1`（CheXbert 指标）
  - `PyYAML`、`python-dateutil`（`tools/utils_github.py` 直接 import）
- 安装/复现环境：

```bash
conda create -n priorrg python=3.10.13 -y
conda activate priorrg
pip install -r local/requirements.txt
```

- 已验证 `torch 2.6.0+cu124` 可识别 3 张 RTX 3090。

## 2. 数据

```text
data/mimic_cxr/priorrg_mimic_cxr_annotation.json     # MIMIC-CXR 标注
data/mimic_cxr/view-positions-dict-mimic.json
data/mimic_abn/priorrg_mimic_abn_annotation.json     # MIMIC-ABN 标注
```

- 标注来自 HuggingFace `MK-runner/PriorRG`。
- MIMIC-CXR 划分：train 240,197 / val 2,113 / test 3,852。
- MIMIC-ABN 划分：train 69,641 / val 586 / test 844；其 test 的 844 个 `id` 全部包含在 MIMIC-CXR test 中。
- MIMIC-ABN 不是另一套影像，而是同一批 MIMIC-CXR 图像的异常病例子集，`--images_dir` 不变，也不需要单独 checkpoint；官方 README 的 MIMIC-ABN checkpoint 链接同样指向 `checkpoints/mimic-cxr`。
- 图像路径形如 `pXX/pYYYYYYY/sZZZZZZZZ/xxx.jpg`，因此 `--images_dir` 必须是 `/srv/datasets/mimic_cxr/images`。

## 3. Checkpoint

`--ckpt_zoo_dir` 指向 `checkpoints/`：

```text
checkpoints/
├── chexbert.pth                                  # 1.3G，硬链接自 ~/.cache/chexbert/
├── radgraph                                      # 432M，RRG_scorers/radgraph.tar.gz
├── google-bert/bert-base-uncased/
├── microsoft/BiomedVLP-CXR-BERT-specialized/
├── microsoft/BiomedVLP-CXR-BERT-general/         # radgraph 归档内部使用
├── microsoft/rad-dino/
├── distilbert/distilgpt2/
└── priorrg/mimic-cxr/
    ├── pretraining/checkpoint/best_model.ckpt                   # 2.18G
    └── report-generation-gpt2/checkpoint/best_model.ckpt        # 3.33G
```

预训练 checkpoint 与模型逐参数核对：497 个 key 完全匹配，无缺失/多余/形状不一致。

## 4. 运行

先激活环境：

```bash
conda activate priorrg
```

```bash
# 单样本推理（含 CheXbert / RadGraph / NLG 指标）
bash local/scripts/single-sample-inference.sh

# MIMIC-CXR：预训练（finetune / inference）
bash local/scripts/mimic-cxr-pretraining-finetune.sh
bash local/scripts/mimic-cxr-pretraining-inference.sh

# MIMIC-CXR：报告生成（finetune / inference）
bash local/scripts/mimic-cxr-report-generation-finetune.sh
bash local/scripts/mimic-cxr-report-generation-inference.sh

# MIMIC-ABN：训练（finetune）
bash local/scripts/mimic-abn-pretraining-finetune.sh
bash local/scripts/mimic-abn-report-generation-finetune.sh

# MIMIC-ABN 评测（复用 MIMIC-CXR checkpoint，只换 annotation）
bash local/scripts/mimic-abn-pretraining-inference.sh
bash local/scripts/mimic-abn-report-generation-inference.sh
```

- 所有脚本在仓库根目录执行 `python local/main_github.py`，因此 import 的是 `local/models`、`local/tools`。
- 所有实验输出统一写到 `experiments/<dataset>/<task>/<version>_<time>/`。

### finetune 与 inference 的区别

- `*-finetune.sh`：训练，调用 `Trainer.fit()`，会更新参数并保存 checkpoint。
- `*-inference.sh`：只评测，调用 `Trainer.test(ckpt_path=...)`，不会训练；`--phase inference` 只是代码里的阶段名。
  - `*-pretraining-inference.sh`：加载预训练/对齐 checkpoint，在 test 上算对齐 loss。
  - `*-report-generation-inference.sh`：加载报告生成 checkpoint，在 test 上生成报告并算 CheXbert/RadGraph/NLG 指标。
- 自己训练只需要 `*-finetune.sh`；`*-inference.sh` 用于训练完后复现表格指标。

### 两阶段训练

1. **阶段一：Pretraining / Alignment**

```bash
bash local/scripts/mimic-cxr-pretraining-finetune.sh
```

输出（`--is_save_checkpoint yes`）：

```text
experiments/mimic_cxr/pretraining/finetune_<timestamp>/
├── console.log                 # nohup/stdout/stderr 的副本
├── log_<timestamp>.log         # 脚本自己的 logger
├── checkpoint/best_model.ckpt
└── configs/config_<timestamp>.yaml
```

2. **阶段二：Report Generation**

```bash
bash local/scripts/mimic-cxr-report-generation-finetune.sh
```

第二阶段默认保存最优 checkpoint（按 `RCB` 选择）：

```text
experiments/mimic_cxr/report-generation-gpt2/finetune_<timestamp>/
├── console.log
├── log_<timestamp>.log
├── checkpoint/best_model.ckpt
├── configs/
└── generated_reports/          # 验证集生成报告
```

默认加载官方预训练权重 `checkpoints/priorrg/mimic-cxr/pretraining/checkpoint/best_model.ckpt`。
如果要接着自己第一阶段训练的结果：

```bash
PRETRAIN_CKPT=$PWD/experiments/mimic_cxr/pretraining/finetune_<timestamp>/checkpoint/best_model.ckpt \
bash local/scripts/mimic-cxr-report-generation-finetune.sh
```

MIMIC-ABN 同理，把脚本换成 `mimic-abn-*.sh` 即可；第二阶段同样可用 `PRETRAIN_CKPT` 指向自己训练的第一阶段权重。

### 训练时长参考

以下按**单张 3090 24G、batch_size=16、num_workers=6** 估算。

**阶段一（实测）**：

- 240,197 条 / batch 16 = 15,012 batches/epoch
- 实测约 `0.98 it/s` → 训练 `4h10m ~ 4h20m` / epoch
- 加上验证和 checkpoint，约 `4.5h/epoch`
- 脚本默认 10 epochs → **约 1.8 ~ 1.9 天**
- 论文写的是 30 epochs；但发布 checkpoint 的 best epoch 是 6（第 7 个 epoch），按 `EarlyStopping patience=15` 推算大约 22 个 epoch 就会停 → **约 4 天**

**阶段二（估算）**：

- 同样 15,012 batches/epoch；多了 GPT-2 decoder，估计 `4.2 ~ 6.0h/epoch`
- 每个 epoch 还要在 test（3,852 条）上 beam search 生成并算指标，约 `0.3 ~ 0.5h`
- 论文 30 epochs → **约 6.5 ~ 8.5 天**
- 脚本默认 50 epochs；发布 checkpoint 的 best epoch 是 17（第 18 个 epoch），按 patience=15 推算大约 33 个 epoch 早停 → **约 7 ~ 10 天**
- 如果一直不早停、跑满 50 epochs → **约 11 ~ 14 天**

> 阶段二是估算，实际以启动后 `console.log` 里的 tqdm ETA 为准。
> 如果能同时用 GPU 0 + GPU 2 做 DDP（`CUDA_VISIBLE_DEVICES=0,2 NUM_GPUS=2`），大约还能快 1.6 ~ 1.8 倍。

### 后台训练（默认 GPU 2）

脚本默认 `CUDA_VISIBLE_DEVICES=2`，并且会自动激活 `priorrg` 环境、设置 `PYTHONUNBUFFERED=1`。每次运行会创建独立目录，所有产出和日志都在一起：

```text
experiments/<dataset>/<task>/<phase>_<timestamp>/
├── console.log
├── log_<timestamp>.log
├── checkpoint/
├── configs/
└── generated_reports/
```

`nohup` 的 stdout/stderr 会通过 `tee` 同时写入 `console.log`。也可以完全不指定日志文件，只需把多余输出丢到 `/dev/null`：

```bash
cd /home/sjx/work/project/PriorRG

nohup bash local/scripts/mimic-cxr-pretraining-finetune.sh > /dev/null 2>&1 &

# 实时查看运行目录里的 console.log（推荐）
tail -f experiments/mimic_cxr/pretraining/finetune_*/console.log
```

> 末尾的 `&` 不能省，否则是前台运行。若写成 `nohup bash ... &` 而不加重定向，`nohup` 会在仓库根目录额外生成一个 `nohup.out`（内容与 `console.log` 相同）；用 `> /dev/null 2>&1` 可以避免这个多余文件。

也可以继续看 nohup 的显式日志文件：

```bash
nohup bash local/scripts/mimic-cxr-pretraining-finetune.sh > my_log.log 2>&1 &
tail -f my_log.log
```

其他命令：

```bash
# 查看脚本自己的 logger
tail -f experiments/mimic_cxr/pretraining/finetune_*/log_*.log

# 查看 GPU 占用
nvidia-smi

# 确认进程
ps -ef | grep mimic-cxr-pretraining-finetune | grep -v grep

# 停止训练
pkill -f mimic-cxr-pretraining-finetune
```

第二阶段同理：

```bash
nohup bash local/scripts/mimic-cxr-report-generation-finetune.sh > my_log_stage2.log 2>&1 &
tail -f experiments/mimic_cxr/report-generation-gpt2/finetune_*/console.log
```

> `nohup ... &` 启动后，关闭 SSH 也不会中断。`console.log` 里会有 tqdm 进度条产生的回车字符，属于正常现象。

### 常用覆盖参数

```bash
DATA_DIR=/srv/datasets/mimic_cxr \
CKPT_DIR=$PWD/checkpoints \
EXP_DIR=$PWD/experiments \
CUDA_VISIBLE_DEVICES=2 \
NUM_GPUS=1 \
NUM_WORKERS=6 \
BATCH_SIZE=16 \
GRAD_ACCUM=4 \
EPOCHS=1 \
bash local/scripts/mimic-cxr-pretraining-finetune.sh
```

- `CUDA_VISIBLE_DEVICES` 选择物理卡，默认 `2`；`NUM_GPUS` 控制 `Trainer(devices=...)`。
- 有效 batch = `BATCH_SIZE × GRAD_ACCUM × NUM_GPUS`。
- 阶段一默认 `16 × 4 = 64`，与作者原始 `32 × 2 = 64` 等效。
- 阶段二默认 `16 × 2 = 32`，与作者脚本一致。
- 3090 24G 上阶段一/阶段二用 `BATCH_SIZE=16` 实测可跑；如果长报告样本仍偶发 OOM，降到 `8`，并把 `GRAD_ACCUM` 相应调成 `8`/`4` 保持有效 batch。
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 已默认设置，可减少显存碎片。
- `EPOCHS` 可用于快速试跑；正式训练用默认值（阶段一 10，阶段二 50）。

> 本机直连 huggingface.co 不通，脚本默认 `HF_ENDPOINT=https://hf-mirror.com`。
> radgraph 首次加载会从镜像拉取 `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext` 到 HF 缓存，之后可离线运行。

## 5. 我们对 local 源码的修改

1. `local/tools/metrics/Radgraph.py` 增加了 `preprocess_reports` 包装：

`radgraph==0.0.9` 的预处理不写入 `"dataset"` 字段，而它配套的 DYGIE 归档推理时要求命名空间 `radgraph__ner_labels`，否则报 `KeyError: 'None__ner_labels'`。包装器在送入模型前补上 `"dataset": "radgraph"`。

2. `local/main_github.py` + `local/tools/utils_github.py` 增加了 `--accumulate_grad_batches` 参数（默认 2），用于在显存不足时降 batch 但保持有效 batch size；同时增加了 `--run_dir`，让脚本把本次运行的 checkpoint、config、日志、生成报告全部写进同一个时间戳目录。

3. 所有 `local/scripts/*.sh` 通过 `setup_run_log` 自动创建 `experiments/<dataset>/<task>/<phase>_<timestamp>/`，并把 stdout/stderr `tee` 到其中的 `console.log`。

根目录同名文件保持作者原样。

另一个本地配置差异：报告生成 finetune 脚本的 `--is_save_checkpoint` 从作者脚本的 `no` 改为 `yes`，这样我们自己训练时会按 `RCB` 保存 `best_model.ckpt`。官方原始脚本仍在 `script_github/` 中保留。

## 6. 已验证

- 单样本 Demo 输出与官方 README 中 v1 示例一致，指标一致：
  `Radgraph-partial 0.8333`、`chexbert_5_micro_f1 0.8`、`BLEU_1 0.8033`、`METEOR 0.4406` 等。
- 真实 MIMIC 数据 `AlignDataset` / `FinetuneDataset` 读取成功，collate 输出 `(B, 3, 518, 518)`。
- 用 MIMIC-CXR test 抽 2 例跑通 `local/main_github.py --phase inference` 全流程（加载 3.33G checkpoint、生成报告、写 CSV、计算全部指标）。
- 两阶段训练均已做过极小数据冒烟测试（4 条 train / 2 条 val，1 epoch）：
  - 阶段一 `Alignment`：反向传播、优化器、`ReduceLROnPlateau`、验证 loss 均正常，train loss 0.741 → 0.674。
  - 阶段二 `TrainLanguageModel`：加载 2.18G 预训练权重、LM loss 反向传播、验证生成与 RCB 指标计算均正常。
- 3090 24G 显存实测：
  - 阶段一 `BATCH_SIZE=16, GRAD_ACCUM=4` 跑 64 条真实训练样本无 OOM。
  - 阶段二 `BATCH_SIZE=16, GRAD_ACCUM=2` 跑 32 条真实训练样本无 OOM。
  - 官方阶段一 `BATCH_SIZE=32` 在 3090 上会在 backward 阶段 OOM。
- MIMIC-ABN annotation 已下载并通过结构与图像路径检查（test 844 例）。
- CheXbert、RadGraph、pycocoevalcap/METEOR 均实测可运行。

## 7. 上游注意事项

`local/models/model_github.py` 的 `TrainLanguageModel.setup()` 在 `fit` 阶段默认仍使用 `'test'` 作为验证集（保持复现官方 checkpoint 的行为）。现在新增了 `--val_split` 参数，正式创新实验建议：

```bash
VAL_SPLIT=val bash local/scripts/mimic-cxr-report-generation-finetune.sh
```

脚本会把它传给 `--val_split`，用 `val`（2,113 条）做模型选择，避免 test 泄漏。

## 8. Stage 2 变化感知分支（A，实验性）

已实现，默认关闭，baseline 不受影响。

### 相关文件

- `local/tools/change_utils.py`：CheXbert 批量标注、new/resolved/stable 定义、prior report 查找。
- `local/tools/build_change_labels.py`：从 current/prior findings 构建变化标签。
- `local/tools/analyze_change_headroom.py`：零训练分析官方/自训练报告的 change 一致性。
- `local/tools/dataset_github.py`：`FinetuneDataset` / `FinetuneCollateFn` 支持 `change_labels`。
- `local/models/model_github.py`：
  - `ChangeEncoder`：当前/prior 对齐、stable/change 分解、change latents。
  - `TrainLanguageModel`：clinical-intent gate + change head + auxiliary change loss。
- `local/scripts/mimic-cxr-report-generation-finetune.sh`：新增 `USE_CHANGE_BRANCH` 等环境变量。

### 构建变化标签

```bash
python local/tools/build_change_labels.py \
  --ann_path data/mimic_cxr/priorrg_mimic_cxr_annotation.json \
  --output data/mimic_cxr/priorrg_change_labels.json \
  --sectioned_csv /srv/datasets/mimic_cxr/mimic_cxr_sectioned.csv \
  --ckpt_dir checkpoints \
  --splits train val test
```

- 13 个 CheXbert finding（排除 No Finding）
- 变化类别：`0=new`, `1=resolved`, `2=stable`, `-100=ignore`
- val/test 的 prior findings 在 annotation 中是 None，脚本会从 `mimic_cxr_sectioned.csv` 按 prior 图像路径里的 study_id 找回。

### 开启变化分支训练

```bash
ANN_PATH=$PWD/data/mimic_cxr/priorrg_mimic_cxr_annotation.json \
CHANGE_LABEL_PATH=$PWD/data/mimic_cxr/priorrg_change_labels.json \
USE_CHANGE_BRANCH=yes \
CHANGE_LOSS_WEIGHT=0.1 \
CHANGE_POS_WEIGHT=3.0 \
CHANGE_CONTEXT_GATE=yes \
CHANGE_NUM_LATENTS=64 \
VAL_SPLIT=val \
bash local/scripts/mimic-cxr-report-generation-finetune.sh
```

baseline：

```bash
USE_CHANGE_BRANCH=no VAL_SPLIT=val \
bash local/scripts/mimic-cxr-report-generation-finetune.sh
```

### 设计要点

1. 当前/prior rad-dino patch 特征做 cross-attention 对齐；
2. `stable` 与 `change` 双流分解（difference / abs difference / elementwise product）；
3. clinical context（indication+history）产生 gate，选择当前检查关心的变化；
4. change latents 拼到 Perceiver encoder outputs，供 GPT-2 decoder cross-attend；
5. change head 预测 13×3，辅助 loss：
   `L = L_LM + change_loss_weight * weighted_CE(change_labels)`；
6. 无 prior 的样本使用 learnable no-prior latents，change loss 忽略。

### 注意

- 该分支默认关闭；不传 `USE_CHANGE_BRANCH=yes` 时与原始 Stage 2 完全一致。
- 当前只支持 `TrainLanguageModel`（`main_github.py` 训练/测试）；`main_single_sample_github.py` 的 one-sample 模型尚未接入变化分支。
- change head 的类别严重不平衡（stable 远多于 new/resolved），`change_pos_weight` 默认 3.0，可按验证集调整。
- 训练前建议先跑小数据 pilot，确认 val 指标方向后再全量。
