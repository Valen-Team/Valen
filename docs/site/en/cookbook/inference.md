---
title: "API and local inference"
description: "Run the same ticket, photo and video through two inference paths."
image: /img/cookbook/api-quickstart.webp
mdx:
  format: mdx
---

# API and local inference

## Replay the API example

Extract the [example bundle](pathname:///cookbook/valen-cookbook.zip) and run `python -m pip install -r requirements.txt` inside `valen-cookbook`.

Save [sheep.jpg](pathname:///cookbook/sheep.jpg) and [momos.mp4](pathname:///cookbook/momos.mp4) beside [api_quickstart.py](pathname:///cookbook/code/api_quickstart.py). Run this command from the extracted directory.

```bash
python api_quickstart.py --asset-dir . --replay only
```

| Input | [Recorded choice](pathname:///cookbook/results.json) |
|---|---|
| [Ticket](/valen/cookbook/routing/) | `text.intent.choice` → `change_address` |
| [Photo](/valen/cookbook/images/) | `image.group.choice` → `flock` |
| [Frame 98](/valen/cookbook/video/) | `video_frame.sauce_color.choice` → `white` |

The client extracts the middle frame. Switch to `--replay off` to send the text and images to the configured [API](/valen/docs/api/).

## Run locally {#local}

Download the complete [ONNX bundle](https://huggingface.co/Valen-Team/Valen-Decision-1.5-0.8B-ONNX) and set `MODEL_DIR` to its local directory. Keep the media files in place. Use the SDK version in `requirements.txt` with ONNX and video support.

```bash
python -m pip install -r requirements.txt 'valen-sdk[onnx,video]'
python local_inference.py --backend onnx \
  --model "$MODEL_DIR" --asset-dir . --output local.json
```

In `local.json` compare `decisions` and `system_one` for the same ticket. The [local script](pathname:///cookbook/code/local_inference.py) also runs the photo and the full video. To compare video answers, first check whether both paths saw the same frames.
