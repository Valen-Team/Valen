---
title: "Run SGLang or vLLM"
description: "Build one of the two serving images and check the same request against your local server."
displayed_sidebar: main
mdx:
  format: mdx
---

# Run SGLang or vLLM

## Before you start

Use Linux x86-64 with a CUDA driver, Docker Buildx and the NVIDIA Container Toolkit. From a [Valen checkout](https://github.com/Valen-Team/Valen), run one of the following pairs of commands. The first start downloads the full model into the mounted cache. The published port accepts local connections only.

## SGLang

Use BF16 for the released backbone. The server listens on port 30000. If you already maintain the runtime, see [plugin installation](https://github.com/Valen-Team/Valen/blob/main/serving/sglang/README.md).

```bash
docker buildx build --platform linux/amd64 --load \
  -t valen-sglang:local -f serving/sglang/docker/Dockerfile .
docker run --rm --gpus device=0 --ipc=host \
  -p 127.0.0.1:30000:30000 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  valen-sglang:local --model-path Valen-Team/Valen-Decision-1.5-2B \
  --served-model-name valen --dtype bfloat16 --host 0.0.0.0 --port 30000
```

## vLLM

The server listens on port 8000. Stop any CPU server using that port first. [Plugin installation](https://github.com/Valen-Team/Valen/blob/main/serving/vllm/README.md).

```bash
docker buildx build --platform linux/amd64 --load \
  -t valen-vllm:local -f serving/vllm/docker/Dockerfile .
docker run --rm --gpus device=0 --ipc=host \
  -p 127.0.0.1:8000:8000 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  valen-vllm:local --model-path Valen-Team/Valen-Decision-1.5-2B \
  --served-model-name valen --host 0.0.0.0 --port 8000
```

## Verify the deployment

In another terminal, set `PORT=30000` for SGLang or `PORT=8000` for vLLM. Send the model alias configured by `--served-model-name`.

```bash
PORT=30000  # Use 8000 for vLLM
curl -fS "http://127.0.0.1:$PORT/v1/decisions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"valen","input":"A cat is on the sofa.",
       "questions":[{"name":"cat","type":"predicate",
                     "instructions":"A cat is present."}]}'
```

Look for `answers[0].name` equal to `cat` and a numeric `probability`. Repeat with a negative input and one [image request](/valen/docs/api/#images) using your local URL. To serve your own export, mount the complete [merged model](/valen/docs/training/checkpoints/) directory read-only and pass its path inside the container to `--model-path`.

[CPU deployment](/valen/docs/deploy/) · [Compare predictions](/valen/docs/evaluation/)
