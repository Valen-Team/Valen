---
title: "模型评测"
description: "在相同条件下比较两个检查点的预测结果。"
mdx:
  format: mdx
---

# 模型评测

## Jev Decision Index

Decision Index 0.4.1 的公开文本与视觉赛道使用 0 至 100 的归一化指数，分数越高越好。

| 模型 | 公开 Text ↑ | 公开 Vision ↑ |
| --- | ---: | ---: |
| Valen-Decision-1.5-0.8B | 54.71 | 58.84 |
| Valen-Decision-1.5-2B | 61.89 | 70.54 |
| Valen-Decision-1.5-4B | 69.01 | 77.85 |
| Valen-Decision-1.5-9B | 70.61 | 79.93 |
| Valen-Decision-1.5-27B | **74.66** | **82.91** |

[查看榜单](https://huggingface.co/spaces/multimodalart/jev-decision-index) · [各尺寸指标、评分输出与运行清单](https://huggingface.co/datasets/Valen-Team/Valen-Decision-Index-Results/blob/main/Valen-Decision-1.5-main16k/RESULTS.md)

## 固定测试条件

固定选项、顺序、温度、媒体预算和推理后端。查看测试结果前先在验证集上确定阈值。

## 评测检查点

在 Valen 源码目录将检查点和 JSONL 路径替换为实际路径。原模型和微调模型应使用不同的输出目录。

```bash
python -m valen.evaluate --checkpoint output/domain/run/latest \
  --data test.jsonl --output output/evaluation
```

## 检查失败样本

从 `metrics.json` 读取汇总指标，从 `predictions.jsonl` 逐题检查预测。报告样本数、失败数和各类别误差。此命令评测 Choice、Noul 和 Score，框和点的定位误差需单独计算。

[后端测试记录](pathname:///cookbook/validation/performance.json)保留了 GGUF Q8 视频测试失败的结果。基准评测协议见 [JevalKit](/docs/jevalkit/)。

<Reliability />
