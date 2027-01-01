---
title: "Locate an object"
description: "Ask for an object by name and read its position in an image."
mdx:
  format: mdx
---

# Locate an object

## Choose an image

[Try the sailboat](/valen/?example=boat) to see a sample box. Press Ask Valen for a fresh prediction. To run the following example, first [install the SDK](/valen/docs/local/).

```bash
curl -fL https://valen-team.github.io/cookbook/code/media/mug-counter.jpg -o mug-counter.jpg
```

## Describe a target

The first image has index 0. With the local SDK you can pass a file path. The HTTP API takes inline data URLs.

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

## Read the box

The four normalized coordinates are left, top, right and bottom. Multiply horizontal values by image width and vertical values by height. Draw the box on the original image and check low-confidence predictions manually.
