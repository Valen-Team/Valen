---
title: "部署服务"
description: "使用决策接口让多个客户端共享本地模型。"
mdx:
  format: mdx
---

# 部署服务

## 启动 CPU 服务

在 [Python SDK 目录](/valen/docs/local/)中执行以下命令。服务将 ONNX 模型注册为 `valen`。

```bash
python -m pip install ".[onnx,server]"
valen serve --model Valen-Team/Valen-Decision-1.5-0.8B-ONNX --model-name valen --port 8000
```

## 验证请求

保持服务运行。在另一个终端发送快速上手中的句子，注意改用本地模型名称。

```bash
curl http://127.0.0.1:8000/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "valen",
    "input": "A cat is on the sofa.",
    "questions": [{
      "name": "cat",
      "type": "predicate",
      "instructions": "A cat is present."
    }]
  }'
```

## 选择运行环境

用完整检查点[启动 SGLang 或 vLLM](/valen/docs/deploy/backends/)。量化 CPU 推理可使用 [GGUF 运行时](https://github.com/Valen-Team/Valen/tree/main/serving/gguf)。切换流量前，分别验证所需的输入和题型。
