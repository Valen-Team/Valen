---
title: "快速上手"
slug: /
description: "调用托管模型做一次是非判断，无需 API 密钥。"
mdx:
  format: mdx
---

import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';

# 快速上手

<Steps>

## 发送请求

提供一句话和一个待判断的陈述。这里我们想知道，句子里是否提到了猫。使用 Python 时请先安装 `requests`。

<Tabs>
<TabItem value="cURL" label="cURL">

```bash
curl https://api.valen-team.workers.dev/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "valen-2b",
    "input": "A cat is on the sofa.",
    "questions": [{
      "name": "cat",
      "type": "predicate",
      "instructions": "A cat is present."
    }]
  }'
```

</TabItem>
<TabItem value="Python" label="Python">

```python
import requests

response = requests.post(
    "https://api.valen-team.workers.dev/v1/decisions",
    json={
        "model": "valen-2b",
        "input": "A cat is on the sofa.",
        "questions": [{
            "name": "cat",
            "type": "predicate",
            "instructions": "A cat is present."
        }]
    }
)
print(response.json()["answers"])
```

</TabItem>
</Tabs>

## 读取结果

在这个例子里，模型判断陈述成立的概率为 99.85%。从 `answers[0].probability` 读取该值，实际返回结果可能略有差异。

```json
{
  "answers": [{
    "name": "cat",
    "type": "predicate",
    "probability": 0.9985074832569883
  }]
}
```

## 更换输入

将 `input` 换成 “A dog is on the sofa.”，保留原问题，再对比两次返回的概率。要从几种动物中选择一种，请使用[选择题](/valen/docs/api/)。

</Steps>
