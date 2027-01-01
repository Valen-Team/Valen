---
title: "定位视频事件"
description: "用同一段视频对比单帧属性和事件首次出现的时间。"
image: /img/cookbook/event-monitoring.webp
mdx:
  format: mdx
---

# 定位视频事件

## 准备视频

把 [momos.mp4](pathname:///cookbook/momos.mp4) 下载到[示例包](pathname:///cookbook/valen-cookbook.zip)的解压目录。两个脚本都在本地解码视频帧。离线回放时请使用原始文件。

```bash
python video_tagging.py --asset-dir . --replay only
python event_monitoring.py --asset-dir . --replay only
```

## 蘸酱是什么颜色

[标签脚本](pathname:///cookbook/code/video_tagging.py)从 196 帧中选取索引为 98 的帧，时间约为 3.27 秒。[输出](pathname:///cookbook/results.json)中的 `sauce_color: white` 只描述这一帧，无法据此判断饺子何时被掰开。

## 饺子何时被掰开 {#events}

[事件脚本](pathname:///cookbook/code/event_monitoring.py)均匀抽取 12 帧，每帧都问相同的两个问题。连续两次采样的概率均达到 0.7 时，取其中较早的时间。

```json
{"plate_served": 1.17, "dumpling_opened": 3.53}
```

上面是 `events` 的回放结果，单位为秒。在 `timeline` 里查看 3.53 秒附近的两次判断。返回 null 表示没有连续两帧达标。短暂动作可能落在两次采样之间，遇到这种情况应加密采样，重新收集结果后再定阈值。

[全部示例](/valen/cookbook/)
