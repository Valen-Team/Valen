---
title: "Rank passages and verify claims"
description: "Check whether a passage answers a question and whether it supports a specific claim."
image: /img/cookbook/citation-check.webp
mdx:
  format: mdx
---

# Rank passages and verify claims

## Rerank the candidates

In the [example bundle](pathname:///cookbook/valen-cookbook.zip), replay the [reranker](pathname:///cookbook/code/rerank.py). The query describes a rider charged twice for the same trip.

```bash
python rerank.py --replay only
```

Keyword search ranks `damage-report` first. Asking whether each passage answers the question moves `card-charged-twice` to the top. Check `answer_with` before generating a reply. It is null when the winning passage scores below 0.7.

The recording gets 3 of 3 first results right after reranking, up from 2 of 3. Those counts describe the three bundled queries.

## Check the citation {#citations}

The [citation checker](pathname:///cookbook/code/citation_check.py) uses a separate [set of sources and claims](pathname:///cookbook/code/citation_check_data.json). It asks two predicate questions per claim, one for support and one for contradiction.

```bash
python citation_check.py --replay only
```

| Recorded case | Decision |
|---|---|
| `c1` reports 4.1 million trips, matching the source. | `supported` |
| `c2` says 40 minutes. The source says 14. | `contradicted` |
| `c6` compares satisfaction across years. The survey lacks that comparison. | `unsupported` |
| `c7` produces inconclusive scores. | `escalate` |

The script checks contradiction first, then support, each at 0.7. When both scores are below 0.3 it marks the claim unsupported. Remaining cases need review. Only unanimous support allows publication, so the recorded `publishable` is false.

## Review a draft reply {#draft}

```bash
python llm_guardrails.py --replay only
```

In the [reply checker](pathname:///cookbook/code/llm_guardrails.py), `d1` is ready to send. The promise of compensation blocks `d2`. Inspect `broken` to see which rules the draft violated.
