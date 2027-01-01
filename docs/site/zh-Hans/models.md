---
title: "选择模型"
description: "先决定模型在哪里运行，再用同一组样例比较不同规模的模型。"
mdx:
  format: mdx
---

# 选择模型

## 托管模型

建议从 `valen-2b` 开始。免费接口也提供 `valen-0.8b` 和 `valen-4b`。接入应用前，先查询当前可用的模型。

```bash
curl https://api.valen-team.workers.dev/v1/models
```

## 本地权重

首次在 CPU 上尝试可以用 [0.8B ONNX 包](/valen/docs/local/)。部署 GPU 服务或微调时，请使用完整检查点。[模型列表](https://huggingface.co/Valen-Team)还提供 9B 和 27B 权重。

## 比较模型

固定问题指令、标签顺序与媒体分辨率，在留出数据上测量延迟和各类别误差。每次更换模型或运行环境后，重新检查[概率校准](/valen/docs/probabilities/)。

[了解一次推理如何回答多道题，以及哪些判断需要复核](/valen/docs/models/how-it-works/)。
