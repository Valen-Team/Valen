---
title: "微调模型"
description: "从一条标注数据开始，使用完整检查点运行 LoRA 微调。"
mdx:
  format: mdx
---

# 微调模型

## 准备数据 {#data}

使用 UTF-8 编码的 JSONL，每行一个样本。训练时把输入放在 `request.state`，以问题 ID 为键组织 `questions`，再用相同 ID 在 `targets` 中给出标注。下面是一条完整的文本样本。

```json
{"group_id":"light-01","request":{"state":"The light is red.","questions":{"stop":{"type":"noul","instructions":"The light is red."}}},"targets":{"stop":{"probabilities":{"true":1,"false":0}}}}
```

| 题型 | `probabilities` 中的键 |
|---|---|
| `noul` | 二元判断使用 `true` 和 `false` |
| `choice` | 与 `criteria` 的候选名称一致 |
| `score` | 按 `criteria` 的顺序，从字符串 `"0"` 开始编号 |

每道已标注题的概率均为非负数，合计为 1。未标注的题省略对应目标。划分训练、验证和测试集时，把同一会话及其改写放在同一组。

## 在本地核对标注

在 Valen 源码仓库根目录检查文本样例，无需加载模型。每条记录都要有 `group_id`，用它把同源样本分到同一集合。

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

预期打印 `4 7`。4 条记录共 9 道题，其中 2 道的概率为 null，只有 7 道参与监督。换成自己的文本样本路径，候选项名称不匹配或概率之和不为 1 时，读取器会报告出错行号。

## 配置训练 {#config}

在支持 CUDA 的训练环境中进入 [Valen 仓库](https://github.com/Valen-Team/Valen)，安装项目并复制配置。下载包含处理器文件的 [0.8B 完整检查点](https://huggingface.co/Valen-Team/Valen-Decision-1.5-0.8B)。

```bash
python -m pip install -e .
cp configs/train/qwen/sft_finetune_lora.json finetune.json
```

启动前核对 `finetune.json` 中的设置。

| 字段 | 首次运行建议 |
|---|---|
| `model.model_path` | 将原生权重放在 `models/Valen-Decision-1.5-0.8B` |
| `data.path` | 先用 `data/smoke/text.jsonl` 验证流程 |
| `training.output` | 使用新目录 `output/valen-finetune/lora` |
| `training.save_every` | 每隔多少步保存一次检查点 |

## 检查进度

```bash
python -m valen.train --config finetune.json
tail -n 1 output/valen-finetune/lora/metrics.jsonl
```

确认 `step` 持续增长，`questions` 大于零。[文本样例](https://github.com/Valen-Team/Valen/blob/main/data/smoke/text.jsonl)只用于验证流程。评估模型效果时换用独立的业务样本。

[恢复与导出](/valen/docs/training/checkpoints/) · [对比评测](/valen/docs/evaluation/) · [领域微调脚本](pathname:///cookbook/code/domain_finetuning.py)
