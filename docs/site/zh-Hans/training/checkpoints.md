---
title: "恢复训练与导出模型"
description: "从 LoRA 检查点续训，检查预测结果，再合并成可部署的模型。"
displayed_sidebar: main
mdx:
  format: mdx
---

# 恢复训练与导出模型

## 保留可恢复的记录

[微调示例](/valen/docs/training/)每次保存都会更新 `latest/`。要保留某一步，等写入结束后复制整个运行目录，包括 `metrics.jsonl` 和 `latest/`。保留 `model_path` 指向的原始权重。

## 从中断处继续

在同一源码目录中运行，保持数据、进程数和优化参数一致。续训会恢复优化器、随机状态和数据读取位置。若换到新的训练阶段，改用 `--initialize` 加载检查点，并指定新的输出目录。两个选项只能选一个。

```bash
python -m valen.train --config finetune.json \
  --resume output/valen-finetune/lora/latest
```

## 检查预测

用文本样例验证检查点能否加载。每条输入记录输出一行，未标注的问题也会得到预测。[评测命令](/valen/docs/evaluation/)则按已标注的问题统计。

```bash
python -m valen.inference \
  --checkpoint output/valen-finetune/lora/latest \
  --data data/smoke/text.jsonl --output predictions.jsonl
wc -l predictions.jsonl
```

## 合并适配器

对联合 SFT 训练，检查最后一条指标的步数与检查点对应，且 `epoch_fraction` 为 1。若步数上限让训练提前停止，先跑完当前轮次再合并。

准备 `validation/general.jsonl`，图片样本合起来要覆盖 `choice`、`noul`、`score` 三种题型。`validation/video.jsonl` 的首条视频记录需同时包含这三种题。确保从当前工作目录可以访问引用的媒体。

```bash
python scripts/export/qwen/merge_checkpoint.py \
  --checkpoint output/valen-finetune/lora/latest \
  --output export/my-model --work export/work \
  --runtime-source . --validation-data validation \
  --attn-implementation sdpa
```

查看 `export/my-model/validation.json`，核对合并前、合并后和重新加载后的预测。在[部署服务](/valen/docs/deploy/backends/)前，用导出的权重再测试一条留出样本。
