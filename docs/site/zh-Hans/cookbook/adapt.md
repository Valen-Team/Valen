---
title: "校准与微调"
description: "从工单分流出发，选择调整复核策略或用新标注微调模型。"
image: /img/cookbook/domain-finetuning.webp
mdx:
  format: mdx
---

# 校准与微调

## 校准分流策略

如果正确队列通常排在第一，但系统自动放行了太多不确定的工单，可以先[校准概率](/valen/docs/probabilities/)。用三组互不重叠的工单分别拟合概率、选择复核策略和测试效果。

按[校准流程](https://github.com/Valen-Team/Valen/tree/main/evaluation/reliability)使用[示例协议](pathname:///cookbook/code/calibration_protocol.json)和准备部署的模型。在[示例包](pathname:///cookbook/valen-cookbook.zip)的解压目录中，将 `MODEL_DIR` 设为本地完整检查点路径，`RUN` 设为校准输出目录。

```bash
python calibrated_ticket_routing.py \
  --model-dir "$MODEL_DIR" --request calibration_request.json \
  --protocol calibration_protocol.json \
  --calibration "$RUN/calibration.json" --policy "$RUN/policy-2.json"
```

将 `policy-2.json` 换成在验证集上选定的策略文件。[脚本](pathname:///cookbook/code/calibrated_ticket_routing.py)只接受一道选择题，格式见[请求样例](pathname:///cookbook/code/calibration_request.json)。检查 `route` 和 `reason`，推理失败的工单会转入 `human_review`。

## 领域微调 {#training}

如果模型反复混淆业务类别，可尝试小规模 LoRA 微调。安装 [Valen 训练包](/valen/docs/training/)，将 `VALEN_DIR` 设为源码仓库路径。[领域微调脚本](pathname:///cookbook/code/domain_finetuning.py)会生成改址、取消订单和其他诉求三类合成工单。请使用新的输出目录。

```bash
python domain_finetuning.py prepare --model "$MODEL_DIR" \
  --recipe "$VALEN_DIR/configs/train/qwen/sft_finetune_lora.json"
python domain_finetuning.py check
```

从 `output/domain/data-check.json` 核对各集合的大小。脚本会检查跨集合的分组 ID 和归一化后的重复文本，语义相同的改写仍需人工检查。用 `output/domain/config.json` [开始训练](/valen/docs/training/)，再用[同一份留出集](/valen/docs/evaluation/)比较两个模型。
