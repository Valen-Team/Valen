---
title: "定位目标"
description: "用文字描述物体，读取它在图片中的位置。"
mdx:
  format: mdx
---

# 定位目标

## 选择图片

[试试找帆船](/valen/?example=boat)，查看示例框。点击发送可获得一次实际预测。运行以下示例前请先[安装 SDK](/valen/docs/local/)。

```bash
curl -fL https://valen-team.github.io/cookbook/code/media/mug-counter.jpg -o mug-counter.jpg
```

## 描述目标

第一张图片的索引是 0。本地 SDK 可以使用文件路径。通过 HTTP 调用时应使用内嵌的 data URL。

```python
from valen_sdk import Valen

with Valen.local("Valen-Team/Valen-Decision-1.5-0.8B-ONNX", variant="fp32") as client:
    result = client.decisions(
        input=[{"role": "user", "content": [{"type": "input_image", "image_url": "mug-counter.jpg"}]}],
        questions=[
            {"name": "mug", "type": "bbox", "instructions": "The blue mug.", "image": 0},
        ],
    )
    mug = result.by_name("mug")
    print(mug.bbox, mug.point, mug.confidence)
```

## 读取定位框

四个归一化坐标依次为左、上、右、下。横坐标乘以图像宽度，纵坐标乘以高度。请在原图上画框，对低置信度结果进行人工复核。
