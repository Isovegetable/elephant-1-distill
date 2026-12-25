# Elephant-1 蒸馏：第一阶段多任务 SFT

本仓库用于复现论文 **Fine-tuning Small Language Models as Efficient Enterprise Search Relevance Labelers** 的第一阶段训练，并为后续 Elephant-1 教师蒸馏保留独立版本。

论文链接：<https://arxiv.org/abs/2601.03211>

## 复现范围

论文的第一阶段是对基础小模型进行 INTERS 多任务监督微调，先增强查询、文档和查询–文档关系理解能力。第一阶段不使用 Elephant-1 标签，也不把自建集、CAsT 2019 或 CAsT 2020 的评估样本用于训练。

论文主流程后续还包括合成查询生成、BM25 难负例挖掘、教师模型 0–4 分标注和第二阶段相关性 SFT。这些阶段不在当前第一阶段脚本中。

论文没有公开完整训练仓库、INTERS 原始文件、企业文档、完整查询模板或教师标注提示词。因此，本仓库是基于论文公开信息实现的可复现脚本，不声称是官方代码复现。

## 论文公开的训练参数

论文在训练设置中报告了以下参数：

| 参数 | 论文设置 |
|---|---:|
| 基础模型 | Phi-3.5 Mini Instruct |
| 第一阶段数据 | INTERS 多任务数据 |
| 后续训练数据 | 合成企业数据、TREC-CAsT、MS MARCO |
| 训练轮数 | 2 epochs |
| 最大序列长度 | 4096 |
| 有效 batch size | 32 |
| 每设备 batch size | 4 |
| 梯度累积步数 | 8 |
| 训练硬件 | 8 × A100 |
| 评估间隔 | 每 80 steps |
| 日志间隔 | 每 40 steps |
| 训练速度 | 约 5.84 samples/s（8 × A100） |

论文没有公开学习率、优化器完整配置、LoRA 配置或 INTERS 的完整字段规范。未公开参数不会被写成论文原始参数。

## 本仓库的 Qwen 适配配置

用户指定学生模型为 Qwen3.5-0.8B 和 Qwen3.5-2B。为保持论文的有效 batch size 和训练长度一致，只调整显存相关的每卡 batch size 与梯度累积：

| 参数 | Qwen3.5-0.8B | Qwen3.5-2B |
|---|---:|---:|
| GPU | A10-0（单卡独立进程） | A10-1（单卡独立进程） |
| 每卡 batch size | 16 | 8 |
| 梯度累积步数 | 2 | 4 |
| 有效 batch size | 32 | 32 |
| 最大序列长度 | 4096 | 4096 |
| 训练轮数 | 2 | 2 |
| 学习率 | 2e-5（本仓库默认） | 1.5e-5（本仓库默认） |
| 评估间隔 | 80 steps | 80 steps |
| 日志间隔 | 40 steps | 40 steps |
| 混合精度 | BF16 | BF16 |
| 训练方式 | LoRA SFT | LoRA SFT |

学习率和 LoRA 参数是本仓库的工程默认值，不是论文报告值。两张 A10 通过 `CUDA_VISIBLE_DEVICES=0,1` 显式限制，不能占用另外两张卡。

## 数据预处理

```bash
python stage1_distill/preprocess_inters.py \
  --input /path/to/inters.jsonl \
  --output-dir artifacts/inters-stage1 \
  --seed 20261224 \
  --valid-ratio 0.1
```

脚本支持 JSONL、JSON 列表和 CSV。输出包括：

- `train.jsonl`
- `valid.jsonl`
- `manifest.json`

每条样本统一为 ChatML `messages`，并记录任务名、来源、输入文件 SHA256、划分随机种子和各任务样本数。缺少输入或目标字段的样本会被记录到 manifest，不会静默进入训练集。

## 训练命令

两张 A10 采用两个独立的单卡进程，每张卡只训练一个模型，不使用 DDP，也不占用其他 GPU。两次运行使用独立输出目录，便于断点续跑。

```bash
PY=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12
export PYTHONPATH=/home/chr/.local/share/chr-qwen4-fp8-smoke-v1/site

CUDA_VISIBLE_DEVICES=0 $PY stage1_distill/train_stage1.py \
  --model Qwen/Qwen3.5-0.8B \
  --train-file artifacts/inters-stage1/processed/train.jsonl \
  --valid-file artifacts/inters-stage1/processed/valid.jsonl \
  --output-dir outputs/qwen35-08b-stage1 \
  --per-device-train-batch-size 16 \
  --gradient-accumulation-steps 2 \
  --learning-rate 2e-5 \
  --epochs 2 --max-length 4096

CUDA_VISIBLE_DEVICES=1 $PY stage1_distill/train_stage1.py \
  --model Qwen/Qwen3.5-2B \
  --train-file artifacts/inters-stage1/processed/train.jsonl \
  --valid-file artifacts/inters-stage1/processed/valid.jsonl \
  --output-dir outputs/qwen35-2b-stage1 \
  --per-device-train-batch-size 8 \
  --gradient-accumulation-steps 4 \
  --learning-rate 1.5e-5 \
  --epochs 2 --max-length 4096
```

启动前先在两条命令上追加 `--dry-run`。单卡有效 batch size 均为 32。训练脚本只对 assistant completion 计算损失，并支持 `--resume-from-checkpoint` 断点续跑。

## 版本和数据边界

- 每次训练必须保存代码版本、数据 manifest、模型版本、随机种子和训练参数。
- 评估集不进入第一阶段训练，也不用于调参。
- 不上传原始数据、人工标签、模型权重、缓存和训练输出。
- 仓库中的默认配置与论文原始参数分开标注，避免把工程假设误写成论文事实。

## 固定的数据版本

第一阶段固定使用公开版 INTERS `train.jsonl`，不根据蒸馏论文中“约 250K”的近似描述补数据。版本锁定文件为本地 `artifacts/inters-stage1/DATA_VERSION.json`。训练前不得替换原始文件、改变随机划分或合并 INTERS 的 dev/test 文件。

## 已准备的 INTERS 数据

INTERS 官方数据和代码来源：

- 数据集：<https://huggingface.co/datasets/yutaozhu94/INTERS>
- 官方仓库：<https://github.com/DaoD/INTERS>

本地准备结果（不上传仓库）：

| 文件 | 记录数 | SHA256 |
|---|---:|---|
| `inters_train_raw.jsonl` | 199,965 原始记录 | `6681c1f81dbd399a50ae5e11e8fcda457620012e61668e7558f6c8c1203759ef` |
| `processed/train.jsonl` | 179,959 | `7c55a33e8d79ab3e118d5a96b1dcb889cd63dd46a3c178888747a9a5761a0255` |
| `processed/valid.jsonl` | 19,996 | `90a77404131d9f4d21a21ef2d956fc5fed4a49082fd16df6ee0074ece7e05b1c` |

原始字段为 `prompt`、`completion`、`source`。预处理时使用 `prompt` 作为用户输入，`completion` 作为监督目标，`source` 作为任务标识。共有 10 条样本缺少输入或目标字段，已排除并写入 `processed/manifest.json`。划分随机种子为 `20261224`，验证比例为 10%。

原始数据和处理后的 JSONL 仅保存在本地 `artifacts/`，仓库 `.gitignore` 会阻止数据文件、模型权重和训练输出进入版本库。
