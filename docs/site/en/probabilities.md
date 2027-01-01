---
title: "Use probabilities"
description: "Turn a distribution into a decision and decide when to defer to a person."
mdx:
  format: mdx
---

# Use probabilities

## Read the right value

For `predicate`, read the probability that the statement holds. For `choice`, compare the probabilities of the supplied alternatives. Include an explicit “other” option if the labels leave gaps.

For `score`, order levels from low to high. A distribution of 0.1, 0.3 and 0.6 over levels 0, 1 and 2 gives a weighted score of 1.5.

## Set a review threshold

For a routing task, try a minimum probability and a minimum gap to the runner-up. These values are illustrative. Select both on validation data by comparing error cost with review volume.

```python
def route(scores):
    first, second = sorted(scores, key=scores.get, reverse=True)[:2]
    if scores[first] < 0.85 or scores[first] - scores[second] < 0.2:
        return "review"
    return first

print(route({"refund": 0.54, "delivery": 0.46}))  # review
```

## Check calibration

Group predictions by probability and compare each group with the observed success rate. Fit temperature on a separate calibration split, freeze the policy, then measure coverage and errors on the test split. [Download the calibration example](/valen/cookbook/).

For example, suppose you automatically route 60 of 100 tickets and misroute three. Coverage is 60%, and the error rate among automated decisions is 3/60 = 5%. The other 40 tickets need manual review. Reporting 3/100 alone hides the cost of review.

[Diagnose a confident mistake](/valen/docs/models/how-it-works/#limits) · [Replay the ticket policy](/valen/cookbook/routing/)
