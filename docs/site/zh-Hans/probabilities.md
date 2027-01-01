---
title: "使用概率"
description: "将概率分布转换为决策，并确定何时交给人工复核。"
mdx:
  format: mdx
---

# 使用概率

## 选择返回值

对 `predicate`，读取陈述成立的概率。对 `choice`，比较给定选项的概率。若候选项不能覆盖所有情况，请显式提供“其他”选项。

对 `score`，将档位按从低到高排列。若 0、1、2 三档概率分别为 0.1、0.3 和 0.6，则加权得分为 1.5。

## 设置复核阈值

工单路由可以同时检查最高概率和前两名的差距。下方数值仅供演示，请在验证集上比较误判成本和人工工作量后确定阈值。

```python
def route(scores):
    first, second = sorted(scores, key=scores.get, reverse=True)[:2]
    if scores[first] < 0.85 or scores[first] - scores[second] < 0.2:
        return "review"
    return first

print(route({"refund": 0.54, "delivery": 0.46}))  # review
```

## 检查校准

按预测概率分组，比较每组的实际命中率。用独立校准集拟合温度，固定策略，再在测试集上测量覆盖率和误差。[下载校准示例](/valen/cookbook/)。

假设 100 张工单中有 60 张自动分流，其中 3 张分错。自动覆盖率是 60%，自动分流的错误率是 3/60，即 5%。另有 40 张需要人工复核。只报 3/100 会掩盖复核工作量。

[排查高概率误判](/valen/docs/models/how-it-works/#limits) · [回放工单分流策略](/valen/cookbook/routing/)
