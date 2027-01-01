---
title: "决策 API"
description: "在一个请求中对同一段文字或图片提问，按名称读取答案。"
mdx:
  format: mdx
---

# 决策 API

## 发送请求

向 `POST /v1/decisions` 发送 `Content-Type: application/json` 请求。从[模型列表](/valen/docs/models/)选择在线模型 ID。免费接口无需密钥。密钥服务 `https://llm-proxy.openxxlab.com` 使用 `Authorization: Bearer $VALEN_API_KEY`，密钥保存在服务端。

```bash
curl https://api.valen-team.workers.dev/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "valen-2b",
    "input": "A cat is on the sofa.",
    "questions": [
      {"name": "animal", "type": "choice",
       "instructions": "Which animal is present?",
       "choices": [{"value":"cat"}, {"value":"dog"}, {"value":"other"}]},
      {"name": "seated", "type": "predicate",
       "instructions": "An animal is on the sofa."}
    ]
  }'
```

## 请求字段 {#request}

| 字段 | 托管接口要求 |
|---|---|
| `model` | `GET /v1/models` 返回的模型 ID |
| `input` | 共享文本，或由 `role` 和 `content` 组成的消息数组 |
| `questions` | 1 至 8 道题，每道题提供唯一的 `name`、`type` 和 1 至 2,000 个字符的 `instructions` |
| `temperature` | 可选正数，默认 1。调高后概率分布更平缓。 |

## 读取答案 {#answers}

成功响应中的 `model` 标明实际回答的模型。`answers` 按请求顺序返回，每项带有原题的 `name` 和 `type`。上例从 `answers[0].choice` 读取动物类别，从 `answers[1].probability` 读取沙发上有动物的概率。

| 类型 | 额外输入 | 读取字段 |
|---|---|---|
| `predicate` | 无 | `probability` 表示陈述成立的概率 |
| `choice` | `choices`，每项含字符串 `value` | 选中的 `choice` 和各项 `probabilities` |
| `score` | `levels`，每项含 `label`，从低到高 | `score` 是从 0 开始的档位期望值，`probabilities` 是各档概率 |
| `bbox` | `image` 指定图片索引，默认 0 | 归一化的 `bbox`、中心点 `point` 和置信度 `confidence` |

选项或档位数量为 2 至 16 个。每项可附加不超过 300 个字符的 `description`。例如 `"levels": [{"label":"poor"},{"label":"fair"},{"label":"good"}]` 对应 0 到 2 分。设阈值前先检查[概率分布](/valen/docs/probabilities/)。

## 发送图片 {#images}

在消息中使用 `input_image`，将 PNG、JPEG 或 WebP 编码为 data URL。下面用 Python 和 `requests` 发送[定位示例](/valen/docs/locate/)中下载到当前目录的杯子照片。

```python
import base64
from pathlib import Path
import requests

image = base64.b64encode(Path("mug-counter.jpg").read_bytes()).decode()
response = requests.post(
    "https://api.valen-team.workers.dev/v1/decisions",
    json={
        "model": "valen-2b",
        "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": "data:image/jpeg;base64," + image}
        ]}],
        "questions": [{"name": "mug", "type": "bbox",
                       "instructions": "The blue mug.", "image": 0}],
    },
    timeout=60,
)
response.raise_for_status()
answers = {a["name"]: a for a in response.json()["answers"]}
print(answers["mug"]["bbox"])
```

## 限制与错误 {#limits}

托管请求的文本控制在 4,000 个字符以内，每次发送一张图片。问题过多时分批提交，视频在客户端[抽帧处理](/valen/cookbook/video/)。

| HTTP | 如何处理 |
|---|---|
| 400 / 422 | 从 `detail` 找到出错字段或超限项，检查请求体和题型所需字段后再发。 |
| 403 | 核对模型 ID 及当前凭据可以访问的模型。 |
| 429 | 如有 `Retry-After`，按其提示等待。否则至少等一分钟再试。 |

[OpenAPI 规格](pathname:///openapi.json)收录了 `/v1/decisions`、`/v1/systemone` 与 `/v1/models`。

## 数据处理 {#data-handling}

Valen 不使用客户 API 输入或输出训练模型。服务会为推理、防滥用与故障排查处理请求。保留期限取决于协议、法律要求和约定的零保留条款。[联系团队](mailto:liuziyu77@sjtu.edu.cn)。
