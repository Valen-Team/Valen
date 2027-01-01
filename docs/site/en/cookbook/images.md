---
title: "Choose a product photo"
description: "Score four photos once, then rank them for two stores."
image: /img/cookbook/product-screening.webp
mdx:
  format: mdx
---

# Choose a product photo

## Replay the photos

The [example bundle](pathname:///cookbook/valen-cookbook.zip) includes all four mug photos. The [scoring script](pathname:///cookbook/code/composite_scoring.py) asks about lighting, background and framing on a three-level scale. Each expected level index ranges from 0 to 2. Divide by 2 before applying weights.

```bash
python composite_scoring.py --replay only
```

## Change the weights

For [the kitchen photo](pathname:///cookbook/code/media/mug-counter.jpg), `dimensions` gives 0.823 for lighting, 0.579 for background and 0.743 for framing. Look up the same filename in `rankings`.

| Store | Lighting / background / framing | Score |
|---|---|---|
| `marketplace` | 30% / 20% / 50% | 0.734 |
| `premium_shop` | 30% / 50% / 20% | 0.685 |

The second store penalizes the busy background more. Edit `PROFILES` and replay to see how the order changes. The model questions stay the same.

## When one failed check matters {#forms}

The [form checker](pathname:///cookbook/code/document_check.py) compares a scan with three known fields and checks for a signature. It uses a separate predicate for each check.

```bash
python document_check.py --replay only
```

Scan A passes. Scan B fails on `return_date` and scan C on `signed`. Any probability below 0.3 rejects the form. Otherwise a value below 0.7 triggers review. A legible name cannot compensate for a missing signature.

## Match a photo to a listing {#products}

For category matching, download [sheep.jpg](pathname:///cookbook/sheep.jpg) beside the scripts and run `python product_screening.py --asset-dir . --replay only`. In the [recorded results](pathname:///cookbook/results.json), the same picture matches the flock listing and fails the cat listing. [Source](pathname:///cookbook/code/product_screening.py) · [All examples](/valen/cookbook/)
