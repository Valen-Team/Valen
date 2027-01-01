---
title: "Resume and export a checkpoint"
description: "Continue a LoRA run, check the saved model and merge it for deployment."
displayed_sidebar: main
mdx:
  format: mdx
---

# Resume and export a checkpoint

## Keep a recoverable run

The [training recipe](/valen/docs/training/) updates `latest/` on every save. After writing finishes, copy the run directory including `metrics.jsonl` and `latest/` to retain a step. Keep the matching base weights available at `model_path`.

## Resume an interrupted run

Run the following from the same checkout with the same data, process count and optimization settings. Resume restores the optimizer, random state and data position. For a new training stage, use `--initialize` with the checkpoint and a new output directory. Choose one of the two flags.

```bash
python -m valen.train --config finetune.json \
  --resume output/valen-finetune/lora/latest
```

## Inspect predictions

Use the text fixture to check loading. Expect one output line per input record, including predictions for questions without labels. [Evaluation](/valen/docs/evaluation/) counts labeled questions separately.

```bash
python -m valen.inference \
  --checkpoint output/valen-finetune/lora/latest \
  --data data/smoke/text.jsonl --output predictions.jsonl
wc -l predictions.jsonl
```

## Merge the adapter

For a joint SFT run, check that the last metric matches the saved step and `epoch_fraction` is 1. If the step cap stopped the run early, finish the epoch before merging.

Prepare `validation/general.jsonl` with image examples spanning `choice`, `noul` and `score`. The first record in `validation/video.jsonl` must contain all three types. Make the referenced media accessible from the working directory.

```bash
python scripts/export/qwen/merge_checkpoint.py \
  --checkpoint output/valen-finetune/lora/latest \
  --output export/my-model --work export/work \
  --runtime-source . --validation-data validation \
  --attn-implementation sdpa
```

Check `export/my-model/validation.json` for agreement before the merge, after the merge and after reloading. Repeat a held-out request with the exported weights before [serving the model](/valen/docs/deploy/backends/).
