---
title: "Find events in a video"
description: "Compare a tag from one frame with the time an event first appears."
image: /img/cookbook/event-monitoring.webp
mdx:
  format: mdx
---

# Find events in a video

## Prepare the clip

Download [momos.mp4](pathname:///cookbook/momos.mp4) into the folder containing the extracted [example bundle](pathname:///cookbook/valen-cookbook.zip). The two scripts share the clip. Both decode frames locally. Keep the original video for offline replay.

```bash
python video_tagging.py --asset-dir . --replay only
python event_monitoring.py --asset-dir . --replay only
```

## What color is the sauce?

The [tagger](pathname:///cookbook/code/video_tagging.py) picks frame 98 of 196 at about 3.27 seconds. The [recorded result](pathname:///cookbook/results.json) is `sauce_color: white`. That answer describes one frame. It cannot tell you when the dumpling opened.

## When does the dumpling open? {#events}

The [event monitor](pathname:///cookbook/code/event_monitoring.py) samples 12 frames evenly and asks the same two questions of each one. It records the first timestamp in a pair of consecutive samples whose probabilities both reach 0.7.

```json
{"plate_served": 1.17, "dumpling_opened": 3.53}
```

This is the `events` field in seconds. Inspect `timeline` around 3.53 to see the two observations. A null value means no pair passed. A brief event may fall between samples. For shorter events, increase the sampling rate and collect new answers before choosing a threshold.

[All examples](/valen/cookbook/)
