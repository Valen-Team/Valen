---
title: "选择函数与提取日期"
description: "先限定可选操作，再判断什么时候需要用户补充信息。"
image: /img/cookbook/function-calling.webp
mdx:
  format: mdx
---

# 选择函数与提取日期

## 选择函数

在[示例包](pathname:///cookbook/valen-cookbook.zip)中运行[函数选择脚本](pathname:///cookbook/code/function_calling.py)。脚本只返回拟调用的函数和参数，实际执行由应用控制。

```bash
python function_calling.py --replay only
```

用户希望与设计团队分享笔记，同时禁止修改。脚本选中 `share_note`，将权限设为只读。

```json
{"function":"share_note","kwargs":{"permission":"view"}}
```

另一条消息先要求设置提醒，又改口要 PDF，结果为 `clarify`。此时向用户展示 `options` 里的两个候选操作。如果只有参数不确定，`clarify_arguments` 对应的 `unsure` 会列出要追问的字段。

## 提取日期 {#dates}

[日期脚本](pathname:///cookbook/code/value_extraction.py)先从[消息](pathname:///cookbook/code/value_extraction_data.json)中找出候选日期，再判断客户是否提出新的送达日期，最后选择对应的原文片段。

```bash
python value_extraction.py --replay only
```

订单 `po-1182` 有四个候选日期。选中的原文 `span` 是 `16 March`，标准化后的 `delivery_date` 是 `2026-03-16`。订单 `po-1190` 的状态为 `no_new_date`，应保留原日期。
