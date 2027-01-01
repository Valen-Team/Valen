---
title: "Decisions API"
description: "Ask several questions about one text or image and match each answer by name."
mdx:
  format: mdx
---

# Decisions API

## Send a request

Use `POST /v1/decisions` with `Content-Type: application/json`. Use [the model list](/valen/docs/models/) to select a hosted ID. The free endpoint accepts requests without a key. The keyed service at `https://llm-proxy.openxxlab.com` accepts `Authorization: Bearer $VALEN_API_KEY`. Keep the key on your server.

```bash
curl https://api.valen-team.workers.dev/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "valen-2b",
    "input": "A cat is on the sofa.",
    "questions": [
      {"name": "animal", "type": "choice",
       "instructions": "Which animal is present?",
       "choices": [{"value":"cat"}, {"value":"dog"}, {"value":"other"}]},
      {"name": "seated", "type": "predicate",
       "instructions": "An animal is on the sofa."}
    ]
  }'
```

## Request fields {#request}

| Field | Hosted API |
|---|---|
| `model` | A model ID from `GET /v1/models` |
| `input` | Shared text or an array of messages with `role` and `content` |
| `questions` | 1–8 questions with a unique `name`, a `type` and 1–2,000 characters of `instructions` each |
| `temperature` | Optional positive number, default 1. Higher values soften the distribution. |

## Read the answers {#answers}

On success `model` identifies the responding model. Each object in `answers` echoes `name` and `type` in request order. For the example above, read `answers[0].choice` for the animal and `answers[1].probability` for the sofa question.

| Type | Extra input | Output |
|---|---|---|
| `predicate` | None | `probability` that the statement holds |
| `choice` | `choices` with a string `value` each | Selected `choice` and per-option `probabilities` |
| `score` | `levels` with a `label` each, lowest first | `score` as the expected zero-based index and per-level `probabilities` |
| `bbox` | `image` index, default 0 | Normalized `bbox`, center `point` and `confidence` |

Supply 2–16 choices or levels. Each optional `description` can contain up to 300 characters. For example, `"levels": [{"label":"poor"},{"label":"fair"},{"label":"good"}]` gives a score from 0 to 2. Inspect [the distribution](/valen/docs/probabilities/) before setting a cutoff.

## Send an image {#images}

Use a message with an `input_image` part. Encode the bytes as a PNG, JPEG or WebP data URL. This Python example uses [the mug photo](/valen/docs/locate/) saved in the current directory and requires `requests`.

```python
import base64
from pathlib import Path
import requests

image = base64.b64encode(Path("mug-counter.jpg").read_bytes()).decode()
response = requests.post(
    "https://api.valen-team.workers.dev/v1/decisions",
    json={
        "model": "valen-2b",
        "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": "data:image/jpeg;base64," + image}
        ]}],
        "questions": [{"name": "mug", "type": "bbox",
                       "instructions": "The blue mug.", "image": 0}],
    },
    timeout=60,
)
response.raise_for_status()
answers = {a["name"]: a for a in response.json()["answers"]}
print(answers["mug"]["bbox"])
```

## Limits and errors {#limits}

For hosted requests, keep text within 4,000 characters and send one image per request. Split longer question sets into batches and [sample video frames](/valen/cookbook/video/) in the client.

| HTTP | What to check |
|---|---|
| 400 / 422 | Read `detail` for the rejected field or limit. Check the body and question-specific fields before resending. |
| 403 | Check the model ID and which models the credential can access. |
| 429 | Honor `Retry-After` when present. Otherwise wait at least a minute before retrying. |

[OpenAPI schema](pathname:///openapi.json) includes `/v1/decisions`, `/v1/systemone` and `/v1/models`.

## Data handling {#data-handling}

Valen does not train on customer API inputs or outputs. The service processes requests for inference, abuse prevention and troubleshooting. Retention depends on agreements, legal requirements and any agreed zero-retention terms. [Contact the team](mailto:liuziyu77@sjtu.edu.cn).
