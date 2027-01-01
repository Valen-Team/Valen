---
title: "Run locally"
description: "Run Valen on a CPU with the Python SDK and ONNX Runtime."
mdx:
  format: mdx
---

# Run locally

## Install the SDK

```bash
git clone --depth 1 https://github.com/Valen-Team/valen-sdk-python.git
cd valen-sdk-python
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[onnx]"
```

## Run a predicate

The first call downloads model files from Hugging Face. The context manager releases the session when the block ends.

```python
from valen_sdk import Valen

with Valen.local("Valen-Team/Valen-Decision-1.5-0.8B-ONNX", variant="fp32") as client:
    result = client.decisions(input="A cat is on the sofa.", questions=[
        {"name": "cat", "type": "predicate", "instructions": "A cat is present."},
    ])
    print(result.by_name("cat").probability)
```

## Work offline

Keep the manifest, graphs and external weights together. Replace the model ID with the local directory and pass `local_files_only=True`. Check the same sample before moving to new inputs.

For Node.js or browser integration see the [JavaScript SDK](https://github.com/Valen-Team/valen-sdk-js). To share one process across clients, [start an HTTP server](/valen/docs/deploy/).

## Compare with an LLM

Use [the SDK comparison script](https://github.com/Valen-Team/valen-sdk-python/blob/main/examples/llm_compare.py) to run one question through Valen and another provider. Keep the same labels and compare tokens, latency and outcomes. The provider receives the input and may charge for the request.
