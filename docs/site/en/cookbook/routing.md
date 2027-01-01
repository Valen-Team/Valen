---
title: "Route a support ticket"
description: "Use three questions to separate intent, evidence and review priority."
image: /img/cookbook/ticket-routing.webp
mdx:
  format: mdx
---

# Route a support ticket

## Replay the ticket

A customer writes “I moved. Can you ship my order to 12 Elm Street instead of the old address?” In the extracted [example bundle](pathname:///cookbook/valen-cookbook.zip), run the [routing script](pathname:///cookbook/code/ticket_routing.py).

```bash
python ticket_routing.py --replay only
```

## Read the decision

The three questions in [samples.json](pathname:///cookbook/code/samples.json) share one message. The [recorded values](pathname:///cookbook/results.json) below are rounded.

| Question | Result | How the application uses it |
|---|---|---|
| `intent` | `change_address` at 0.9998 | Pick a queue from five options. |
| `address_change` | 0.9990 | Check the request for an address change separately. |
| `explicitness` | 1.956 out of 2 | Prioritize the review queue. |

The script assigns a queue only if the top probability reaches 0.8 and leads the runner-up by at least 0.2. An address change also requires a predicate probability of at least 0.8. A failed check sends the ticket to `human_review`.

Review priority is the predicate probability times the explicitness score divided by two, about 0.977 here. The action stays `review_request_before_changing_order`. An operator still confirms the change.

## Test a missing category {#unknown}

Try the [unknown-category script](pathname:///cookbook/code/unknown_categories.py) and inspect its [recorded cases](pathname:///cookbook/validation/unknown-categories/summary.json). Without the correct queue, even a high probability can point to the wrong action. Add a described fallback option, then [calibrate the thresholds](/valen/docs/probabilities/) on your own tickets.

## Route a delivery complaint {#delivery}

The [support router](pathname:///cookbook/code/skill_support_router.py) checks the message together with order status.

```bash
python skill_support_router.py --order-status delivered \
  --message "Order was super late AND they forgot my drink" --replay only
```

The ticket mentions both a delay and a missing item. The recorded `route.queue` is `human_review`.

[Open the interactive ticket](/valen/?example=ticket) · [All examples](/valen/cookbook/)
