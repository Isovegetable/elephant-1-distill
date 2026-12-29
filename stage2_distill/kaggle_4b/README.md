# Qwen3-Reranker-4B 直接蒸馏

本目录记录 Kaggle 私有作业 elephant-stage2-reranker-4b 第 1 版。基础权重为 Qwen/Qwen3-Reranker-4B，固定 revision 为 22e683669bc0f0bd69640a1354a6d0aebcfeede5。训练使用两张 T4、FP16、LoRA 和两轮监督微调。每卡 batch 为 1，累计 16 次，有效 batch 为 32。每 80 步验证，每 20 步保存。

私有输入需要 train.jsonl、valid.jsonl、manifest.json 和固定的 CAsT 2021 inputs.json。训练和验证分别包含 28,345 条和 3,155 条。文件校验值见上一级的 direct_v1_manifest.json 和 worker.py。测试人工分仅在本地计算指标时读取。

在本目录运行以下命令生成 Notebook 并提交首段。已在运行的实验无需再提交。

```sh
python3 build.py
kaggle kernels push -p kernel --accelerator NvidiaTeslaT4
```

每段约运行五小时。下载上段输出，核对 progress.json 和完整的 Trainer checkpoint，下一段在 kernel-metadata.json 的 dataset_sources 中附加该断点的私有数据集，再提交。应只挂载本实验最新断点。最终输出包括 run/final 下的 LoRA adapter 与 tokenizer、逐条预测数据库和计时文件。加载 adapter 时使用上述固定版本的底座。

将 eval/paper_metrics.py 放到含 ids.json 与 labels.json 的本地评测目录，运行 python3 paper_metrics.py 路径/到/predictions.sqlite3。Full NDCG 和含平局的三向 Pairwise Accuracy 按查询取平均。
