---
title: "Choose a model"
description: "Choose where to run Valen, then compare sizes on the same examples."
mdx:
  format: mdx
---

# Choose a model

## Hosted models

Start with `valen-2b`. The free endpoint also offers `valen-0.8b` and `valen-4b`. Check the list before pinning a model in your app.

```bash
curl https://api.valen-team.workers.dev/v1/models
```

## Local weights

For a first CPU test use the [0.8B ONNX bundle](/valen/docs/local/). For a GPU service or fine-tuning, start from a complete checkpoint. The [model collection](https://huggingface.co/Valen-Team) also includes 9B and 27B weights.

## Compare candidates

Keep the instructions, label order and media resolution fixed. Measure latency and errors by class on held-out data. Check [calibration](/valen/docs/probabilities/) again whenever the model or runtime changes.

[How one model pass answers several questions, and when to review a result](/valen/docs/models/how-it-works/).
