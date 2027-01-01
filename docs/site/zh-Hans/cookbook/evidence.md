---
title: "检索资料与核查引用"
description: "先判断段落能否回答问题，再检查引用能否支撑具体说法。"
image: /img/cookbook/citation-check.webp
mdx:
  format: mdx
---

# 检索资料与核查引用

## 重排候选段落

用户问同一趟骑行被扣了两次费，能否退款。在[示例包](pathname:///cookbook/valen-cookbook.zip)中回放[重排脚本](pathname:///cookbook/code/rerank.py)。

```bash
python rerank.py --replay only
```

关键词检索把 `damage-report` 排在第一。逐段判断是否能回答问题后，`card-charged-twice` 排到了第一。生成回复前先看 `answer_with`，若首选段落得分低于 0.7，该字段为空。

回放中，首条结果命中的查询数从 2 条变成了 3 条。这里一共只有 3 条样例。

## 核查引用 {#citations}

[引用核查脚本](pathname:///cookbook/code/citation_check.py)使用另一组[资料和论断](pathname:///cookbook/code/citation_check_data.json)。每条论断都问两次，分别检查原文是否支持、是否与之矛盾。

```bash
python citation_check.py --replay only
```

| 回放样例 | 判断 |
|---|---|
| `c1` 提到 410 万次骑行，与原文一致。 | `supported` |
| `c2` 写的是 40 分钟，原文为 14 分钟。 | `contradicted` |
| `c6` 比较两年的满意度，调查中没有这项对比。 | `unsupported` |
| `c7` 的判断不够明确。 | `escalate` |

脚本先检查矛盾概率，再检查支持概率，两者阈值均为 0.7。若两项均低于 0.3，标为缺少依据。其余情况交给人工复核。只有全部论断都有依据时才允许发布，所以本例 `publishable` 为 false。

## 审核回复草稿 {#draft}

```bash
python llm_guardrails.py --replay only
```

[审核脚本](pathname:///cookbook/code/llm_guardrails.py)允许发送 `d1`，拦截了承诺赔偿的 `d2`。从 `broken` 可查到具体触发的规则。
