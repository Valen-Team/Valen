---
title: "Calibrate and fine-tune"
description: "Adjust a review policy or test whether new labels improve routing."
image: /img/cookbook/domain-finetuning.webp
mdx:
  format: mdx
---

# Calibrate and fine-tune

## Calibrate a routing policy

If the right queue usually ranks first but too many uncertain tickets go through, start with [calibration](/valen/docs/probabilities/). Use separate groups of tickets to fit probabilities, choose the review policy and test it.

Follow the [calibration workflow](https://github.com/Valen-Team/Valen/tree/main/evaluation/reliability) with the [protocol](pathname:///cookbook/code/calibration_protocol.json) and the same model you plan to serve. In the extracted [example bundle](pathname:///cookbook/valen-cookbook.zip), set `MODEL_DIR` to the full local checkpoint and `RUN` to the calibration output directory.

```bash
python calibrated_ticket_routing.py \
  --model-dir "$MODEL_DIR" --request calibration_request.json \
  --protocol calibration_protocol.json \
  --calibration "$RUN/calibration.json" --policy "$RUN/policy-2.json"
```

Use the policy file selected on your validation data. The [script](pathname:///cookbook/code/calibrated_ticket_routing.py) expects one choice question, as in the [sample request](pathname:///cookbook/code/calibration_request.json). Check `route` and `reason`. An inference error sends the ticket to `human_review`.

## Fine-tune on domain data {#training}

If the model repeatedly confuses domain labels, try a small LoRA run. Install the [Valen training package](/valen/docs/training/) and set `VALEN_DIR` to the checkout. The [domain script](pathname:///cookbook/code/domain_finetuning.py) prepares synthetic address changes, cancellations and other requests. Use a fresh output directory.

```bash
python domain_finetuning.py prepare --model "$MODEL_DIR" \
  --recipe "$VALEN_DIR/configs/train/qwen/sft_finetune_lora.json"
python domain_finetuning.py check
```

Inspect `output/domain/data-check.json` for split sizes. The check catches shared group IDs and duplicate normalized text. Review paraphrases separately. Use `output/domain/config.json` to [train](/valen/docs/training/) and compare both models on the [same held-out set](/valen/docs/evaluation/).
