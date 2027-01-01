---
title: "How Valen makes decisions"
description: "Follow one input through the shared model pass and learn which answers need a second check."
displayed_sidebar: main
mdx:
  format: mdx
---

# How Valen makes decisions

## Share one input

A support ticket can contain a shipping request, a reason and a new address. [Ask three questions](/valen/cookbook/routing/) in the same request. The released models encode the shared input once in a single forward pass, with separate decision positions for the questions. Adding questions still consumes context. Combine questions about one case and keep unrelated tickets separate.

## Score a candidate

For each candidate, the Mixer head combines four signals from the backbone. They represent the shared context, the instruction, the candidate and the question's decision position. It produces one logit per candidate. The model converts the logits into probabilities with `softmax(logits / temperature)`. A response with zero generated tokens can still represent a full model pass.

A `bbox` question uses a separate grounding head to [locate the object](/valen/docs/locate/). Compare box coordinates against the original image before using them.

## Where predictions go wrong {#limits}

| Symptom | What to try |
|---|---|
| A wrong queue gets a high probability | Check that the right answer exists. Give “other” an explicit description and review those cases. |
| Adding a greeting changes the result | Include both the original and the rewritten ticket in the same evaluation split. Check errors by intent. |
| A middle score hides disagreement | Compare distributions. Both `[0.5, 0, 0.5]` and `[0, 1, 0]` have an expected score of 1. |
| A rule combines several conditions and arithmetic | Ask for each observation, then compute totals and apply the rule in code. |

## Test the boundary

In a [recorded missing-category experiment](pathname:///cookbook/validation/unknown-categories/summary.json), removing the address-change option led a model to choose shipment tracking for an address change. Test your own missing classes before setting an automation threshold.

[Choose a model](/valen/docs/models/) · [Inspect reliability](/valen/docs/evaluation/) · [Technical report](/blog/valen-decision-1.5-technical-report/)
