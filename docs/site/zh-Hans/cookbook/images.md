---
title: "挑选商品图片"
description: "给四张照片各打一次分，再按两家店铺的偏好分别排序。"
image: /img/cookbook/product-screening.webp
mdx:
  format: mdx
---

# 挑选商品图片

## 回放照片评分

[示例包](pathname:///cookbook/valen-cookbook.zip)自带四张杯子照片。[评分脚本](pathname:///cookbook/code/composite_scoring.py)分别给光线、背景和构图设定三个档位。各项返回的档位期望值在 0 到 2 之间，先除以 2 再加权。

```bash
python composite_scoring.py --replay only
```

## 改变权重

以[厨房里的杯子](pathname:///cookbook/code/media/mug-counter.jpg)为例，`dimensions` 中的光线、背景、构图得分分别约为 0.823、0.579 和 0.743。在 `rankings` 中找到同名文件，对比两家店铺的结果。

| 店铺 | 光线 / 背景 / 构图 | 综合分 |
|---|---|---|
| `marketplace` | 30% / 20% / 50% | 0.734 |
| `premium_shop` | 30% / 50% / 20% | 0.685 |

第二家店更看重干净的背景，因此这张图得分更低。修改 `PROFILES` 再回放，就可以比较新的排序，无需改动模型问题。

## 哪些检查不能取平均 {#forms}

[表单核对脚本](pathname:///cookbook/code/document_check.py)逐项比对扫描件和三项已知字段，并检查是否签名。每项都使用一道独立的是非题。

```bash
python document_check.py --replay only
```

样本 A 通过，B 的 `return_date` 不符，C 缺少签名。任一项低于 0.3 就拒绝。其余样本只要有一项低于 0.7 就送审。姓名再清晰也不能抵消缺少签名的问题。

## 核对商品图文 {#products}

要检查图文是否匹配，把 [sheep.jpg](pathname:///cookbook/sheep.jpg) 下载到脚本目录，执行 `python product_screening.py --asset-dir . --replay only`。[回放结果](pathname:///cookbook/results.json)显示，同一张照片在羊群商品下通过，在猫群商品下判为类别不符。[查看脚本](pathname:///cookbook/code/product_screening.py) · [全部示例](/valen/cookbook/)
