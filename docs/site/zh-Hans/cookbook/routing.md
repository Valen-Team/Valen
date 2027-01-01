---
title: "给客服工单分流"
description: "用三个问题分别判断客户意图、改址证据和复核优先级。"
image: /img/cookbook/ticket-routing.webp
mdx:
  format: mdx
---

# 给客服工单分流

## 回放工单

客户留言说自己搬家了，希望订单改寄到 Elm Street 12 号。在解压后的[示例包](pathname:///cookbook/valen-cookbook.zip)中运行[分流脚本](pathname:///cookbook/code/ticket_routing.py)。

```bash
python ticket_routing.py --replay only
```

## 读懂结果

[samples.json](pathname:///cookbook/code/samples.json) 里的三道题共用同一条留言。下表对[回放结果](pathname:///cookbook/results.json)做了四舍五入。

| 问题 | 结果 | 用途 |
|---|---|---|
| `intent` | `change_address`，概率 0.9998 | 从五个队列中选一个。 |
| `address_change` | 0.9990 | 单独确认客户是否要求改址。 |
| `explicitness` | 1.956，满分 2 | 给待复核的工单排序。 |

脚本要求第一名概率至少为 0.8，且领先第二名至少 0.2。选中改址时，还要求独立判断的概率至少为 0.8。任一条件不满足，工单就进入 `human_review`。

复核优先级等于改址概率乘以明确程度，再除以 2，本例约为 0.977。即使分流成功，动作仍为 `review_request_before_changing_order`，实际改址前还需人工确认。

## 如果缺少正确类别 {#unknown}

查看[未知类别脚本](pathname:///cookbook/code/unknown_categories.py)和[实验记录](pathname:///cookbook/validation/unknown-categories/summary.json)。候选队列缺少正确选项时，模型也可能给错误选项很高的概率。给“其他”写明适用条件，再用自己的工单[校准阈值](/valen/docs/probabilities/)。

## 处理外卖投诉 {#delivery}

[外卖客服脚本](pathname:///cookbook/code/skill_support_router.py)会结合订单状态判断投诉内容。

```bash
python skill_support_router.py --order-status delivered \
  --message "Order was super late AND they forgot my drink" --replay only
```

客户同时提到送达延误和饮料漏送。回放结果中 `route.queue` 为 `human_review`，工单转人工。

[在首页试用工单示例](/valen/?example=ticket) · [全部示例](/valen/cookbook/)
