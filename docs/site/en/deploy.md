---
title: "Deploy a server"
description: "Share a local model through a Decisions endpoint."
mdx:
  format: mdx
---

# Deploy a server

## Start a CPU service

Run these commands from the [Python SDK checkout](/valen/docs/local/). The server loads the ONNX bundle under the name `valen`.

```bash
python -m pip install ".[onnx,server]"
valen serve --model Valen-Team/Valen-Decision-1.5-0.8B-ONNX --model-name valen --port 8000
```

## Check a request

Leave the server running. In another terminal, send the same sentence used in Quickstart. Use the local model name.

```bash
curl http://127.0.0.1:8000/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "valen",
    "input": "A cat is on the sofa.",
    "questions": [{
      "name": "cat",
      "type": "predicate",
      "instructions": "A cat is present."
    }]
  }'
```

## Choose a runtime

[Start SGLang or vLLM](/valen/docs/deploy/backends/) with a full checkpoint. For quantized CPU inference use the [GGUF runtime](https://github.com/Valen-Team/Valen/tree/main/serving/gguf). Test each input and question type before switching traffic.
