---
title: "Evaluations"
description: "Compare predictions from two checkpoints under identical conditions."
mdx:
  format: mdx
---

# Evaluations

## Jev Decision Index

The public Text and Vision tracks of Decision Index 0.4.1 use a normalized scale of 0 to 100. Higher scores are better.

| Model | Public Text ↑ | Public Vision ↑ |
| --- | ---: | ---: |
| Valen-Decision-1.5-0.8B | 54.71 | 58.84 |
| Valen-Decision-1.5-2B | 61.89 | 70.54 |
| Valen-Decision-1.5-4B | 69.01 | 77.85 |
| Valen-Decision-1.5-9B | 70.61 | 79.93 |
| Valen-Decision-1.5-27B | **74.66** | **82.91** |

[Leaderboard](https://huggingface.co/spaces/multimodalart/jev-decision-index) · [Per-size metrics, scorer outputs and run manifests](https://huggingface.co/datasets/Valen-Team/Valen-Decision-Index-Results/blob/main/Valen-Decision-1.5-main16k/RESULTS.md)

## Freeze the test

Keep candidates, order, temperature, media budgets and backend fixed. Choose thresholds on validation data before reading test results.

## Evaluate a checkpoint

From your Valen checkout, replace the checkpoint and JSONL paths with your own. Choose separate output directories for the original model and the adapted model.

```bash
python -m valen.evaluate --checkpoint output/domain/run/latest \
  --data test.jsonl --output output/evaluation
```

## Inspect failures

Read `metrics.json` for aggregates and `predictions.jsonl` for each question. Report counts, failures and per-class errors. This command covers Choice, Noul and Score. For boxes and points, compute localization errors separately.

The [backend probes](pathname:///cookbook/validation/performance.json) include a failed GGUF Q8 video test. See [JevalKit](/docs/jevalkit/) for benchmark protocols.

<Reliability />
