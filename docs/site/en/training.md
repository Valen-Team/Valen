---
title: "Fine-tune Valen"
description: "Check a labeled record and run the LoRA training recipe with a complete checkpoint."
mdx:
  format: mdx
---

# Fine-tune Valen

## Prepare the data {#data}

Write one UTF-8 JSON object per line. Training uses `request.state` and a mapping of question IDs to questions. The same IDs identify their labels in `targets`. Here is a complete text record.

```json
{"group_id":"light-01","request":{"state":"The light is red.","questions":{"stop":{"type":"noul","instructions":"The light is red."}}},"targets":{"stop":{"probabilities":{"true":1,"false":0}}}}
```

| Question | Keys in `probabilities` |
|---|---|
| `noul` | `true` and `false` for a binary judgment |
| `choice` | Names from the `criteria` mapping |
| `score` | String indices starting at `"0"` in the order of `criteria` |

Keep the probabilities for each labeled question nonnegative and summing to one. Omit the target for an unlabeled question. Group variants of one conversation together when splitting training, validation and test data.

## Check the labels locally

From the Valen checkout, check the text fixture before loading any weights. Each record needs a `group_id` to keep related examples in one split.

```bash
python - <<'CHECK'
from valen.data.schema import read_jsonl

rows = read_jsonl("data/smoke/text.jsonl")
labels = [t for row in rows
          for t in row.get("targets", {}).values()
          if t and t.get("probabilities") is not None]
print(len(rows), len(labels))
CHECK
```

Expect `4 7`. Two of the nine questions have null probabilities. The reader checks candidate names and probability sums and reports the line of an invalid record. Replace the path with your own text sample to check it.

## Configure the run {#config}

From the [Valen repository](https://github.com/Valen-Team/Valen) on a CUDA training host, install the package and copy the configuration. Download the full [0.8B checkpoint](https://huggingface.co/Valen-Team/Valen-Decision-1.5-0.8B) with its processor files.

```bash
python -m pip install -e .
cp configs/train/qwen/sft_finetune_lora.json finetune.json
```

Check these paths in `finetune.json` before starting.

| Key | Value for a first run |
|---|---|
| `model.model_path` | `models/Valen-Decision-1.5-0.8B` with native weights |
| `data.path` | `data/smoke/text.jsonl` for a pipeline check |
| `training.output` | `output/valen-finetune/lora` in a fresh directory |
| `training.save_every` | Checkpoint interval in steps |

## Check progress

```bash
python -m valen.train --config finetune.json
tail -n 1 output/valen-finetune/lora/metrics.jsonl
```

Check that `step` advances and `questions` is positive. The [text fixture](https://github.com/Valen-Team/Valen/blob/main/data/smoke/text.jsonl) only checks the training pipeline. Use separate domain data to measure quality.

[Resume or export](/valen/docs/training/checkpoints/) · [Evaluate both models](/valen/docs/evaluation/) · [Domain example](pathname:///cookbook/code/domain_finetuning.py)
