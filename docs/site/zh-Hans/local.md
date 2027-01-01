---
title: "本地运行"
description: "通过 Python SDK 和 ONNX Runtime 在 CPU 上运行 Valen。"
mdx:
  format: mdx
---

# 本地运行

## 安装 SDK

```bash
git clone --depth 1 https://github.com/Valen-Team/valen-sdk-python.git
cd valen-sdk-python
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[onnx]"
```

## 判断条件

首次调用会从 Hugging Face 下载模型文件。退出上下文后，SDK 会释放会话。

```python
from valen_sdk import Valen

with Valen.local("Valen-Team/Valen-Decision-1.5-0.8B-ONNX", variant="fp32") as client:
    result = client.decisions(input="A cat is on the sofa.", questions=[
        {"name": "cat", "type": "predicate", "instructions": "A cat is present."},
    ])
    print(result.by_name("cat").probability)
```

## 离线运行

将清单、计算图和外部权重保存在同一目录结构中。把模型 ID 换成本地目录，设置 `local_files_only=True`，先复测相同样例。

在 Node.js 或浏览器中使用时请参阅 [JavaScript SDK](https://github.com/Valen-Team/valen-sdk-js)。多个客户端共用一个进程时，可[启动 HTTP 服务](/valen/docs/deploy/)。

## 与大模型比较 {#compare-with-an-llm}

使用 [SDK 对照脚本](https://github.com/Valen-Team/valen-sdk-python/blob/main/examples/llm_compare.py)向 Valen 和另一个服务商发送相同问题。在标签一致的条件下比较令牌数、延迟和结果。对方服务会收到输入，并可能收取调用费用。
