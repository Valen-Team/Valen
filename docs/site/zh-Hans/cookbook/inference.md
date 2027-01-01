---
title: "API 与本地推理"
description: "用同一张工单、一张照片和一段视频核对两种推理方式。"
image: /img/cookbook/api-quickstart.webp
mdx:
  format: mdx
---

# API 与本地推理

## 回放 API 示例

解压[示例包](pathname:///cookbook/valen-cookbook.zip)，进入 `valen-cookbook` 目录，执行 `python -m pip install -r requirements.txt`。

将 [sheep.jpg](pathname:///cookbook/sheep.jpg) 和 [momos.mp4](pathname:///cookbook/momos.mp4) 下载到 [api_quickstart.py](pathname:///cookbook/code/api_quickstart.py) 所在目录，在该目录执行。

```bash
python api_quickstart.py --asset-dir . --replay only
```

| 输入 | [回放结果](pathname:///cookbook/results.json) |
|---|---|
| [工单](/valen/cookbook/routing/) | `text.intent.choice` → `change_address` |
| [照片](/valen/cookbook/images/) | `image.group.choice` → `flock` |
| [第 98 号帧](/valen/cookbook/video/) | `video_frame.sauce_color.choice` → `white` |

视频由客户端抽取中间帧。换成 `--replay off` 会把文本和图片发给配置的 [API](/valen/docs/api/)。

## 本地推理 {#local}

下载完整的 [ONNX 模型包](https://huggingface.co/Valen-Team/Valen-Decision-1.5-0.8B-ONNX)，将 `MODEL_DIR` 设为本地模型目录。保留上面的素材，给 `requirements.txt` 指定的 SDK 安装 ONNX 和视频依赖。

```bash
python -m pip install -r requirements.txt 'valen-sdk[onnx,video]'
python local_inference.py --backend onnx \
  --model "$MODEL_DIR" --asset-dir . --output local.json
```

在 `local.json` 中对比 `decisions` 和 `system_one` 对同一工单的判断。[本地脚本](pathname:///cookbook/code/local_inference.py)还会处理照片和完整视频。比较视频结果前，先核对两条路径实际使用了哪些帧。
