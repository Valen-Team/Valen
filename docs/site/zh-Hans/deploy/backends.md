---
title: "部署 SGLang 或 vLLM"
description: "选择一种推理镜像，在本机用同一请求验证服务。"
displayed_sidebar: main
mdx:
  format: mdx
---

# 部署 SGLang 或 vLLM

## 准备环境

使用 Linux x86-64，准备 CUDA 驱动、Docker Buildx 和 NVIDIA Container Toolkit。从 [Valen 源码目录](https://github.com/Valen-Team/Valen)运行下面任意一组命令。首次启动会把完整模型下载到挂载的缓存目录。映射端口仅允许本机访问。

## SGLang

主干权重按 BF16 加载，默认使用 30000 端口。已有运行环境可参考[插件安装步骤](https://github.com/Valen-Team/Valen/blob/main/serving/sglang/README_zh.md)。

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

默认使用 8000 端口。若之前的 CPU 服务仍占用该端口，请先停止它。[插件安装步骤](https://github.com/Valen-Team/Valen/blob/main/serving/vllm/README_zh.md)。

```bash
docker buildx build --platform linux/amd64 --load \
  -t valen-vllm:local -f serving/vllm/docker/Dockerfile .
docker run --rm --gpus device=0 --ipc=host \
  -p 127.0.0.1:8000:8000 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  valen-vllm:local --model-path Valen-Team/Valen-Decision-1.5-2B \
  --served-model-name valen --host 0.0.0.0 --port 8000
```

## 验证部署

另开终端。SGLang 使用 `PORT=30000`，vLLM 使用 `PORT=8000`。请求中的模型名要与 `--served-model-name` 一致。

```bash
PORT=30000  # vLLM 改为 8000
curl -fS "http://127.0.0.1:$PORT/v1/decisions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"valen","input":"A cat is on the sofa.",
       "questions":[{"name":"cat","type":"predicate",
                     "instructions":"A cat is present."}]}'
```

确认 `answers[0].name` 为 `cat`，且 `probability` 为数值。再试一个反例，并将[图片请求](/valen/docs/api/#images)的地址改为本地服务测试。若使用自己导出的模型，将[合并后的完整目录](/valen/docs/training/checkpoints/)以只读方式挂载到容器，把容器内路径传给 `--model-path`。

[CPU 部署](/valen/docs/deploy/) · [对比预测](/valen/docs/evaluation/)
