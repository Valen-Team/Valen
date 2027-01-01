---
title: "Quickstart"
slug: /
description: "Ask the hosted model a yes-or-no question. No API key required."
mdx:
  format: mdx
---

import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';

# Quickstart

<Steps>

## Send a request

Give Valen a sentence and a statement to check. Here we want to know whether the sentence mentions a cat. For Python, install `requests` first.

<Tabs>
<TabItem value="cURL" label="cURL">

```bash
curl https://api.valen-team.workers.dev/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "valen-2b",
    "input": "A cat is on the sofa.",
    "questions": [{
      "name": "cat",
      "type": "predicate",
      "instructions": "A cat is present."
    }]
  }'
```

</TabItem>
<TabItem value="Python" label="Python">

```python
import requests

response = requests.post(
    "https://api.valen-team.workers.dev/v1/decisions",
    json={
        "model": "valen-2b",
        "input": "A cat is on the sofa.",
        "questions": [{
            "name": "cat",
            "type": "predicate",
            "instructions": "A cat is present."
        }]
    }
)
print(response.json()["answers"])
```

</TabItem>
</Tabs>

## Read the answer

In this example the model assigns a probability of 99.85% to the statement. Read `answers[0].probability`. Your result may differ slightly.

```json
{
  "answers": [{
    "name": "cat",
    "type": "predicate",
    "probability": 0.9985074832569883
  }]
}
```

## Try your own input

Change `input` to “A dog is on the sofa.” Repeat the request and compare probabilities. To choose between animals, use a [choice question](/valen/docs/api/).

</Steps>
