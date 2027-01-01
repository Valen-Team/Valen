<p align="center">
  <img src="assets/branding/valen-mark-white.png" alt="Valen" width="104">
</p>

<h1 align="center">Valen-Decision</h1>

<p align="center"><strong>Fast Decisions. Continuous Evolution.</strong></p>

<p align="center">
  Multimodal System One decision models. Feed text, images, or video once; get calibrated probabilities and visual bounding boxes in a single forward pass—no chain-of-thought generation required.
</p>

<p align="center">
  <a href="https://huggingface.co/collections/Valen-Team/valen-decision-15"><img src="https://img.shields.io/badge/Valen--Decision--1.5-0.8%2F2%2F4%2F9%2F27B-3964FE?style=flat&amp;labelColor=1E232C" alt="Valen-Decision-1.5: 0.8/2/4/9/27B"></a>
  <a href="https://arxiv.org/abs/2612.19976"><img src="https://img.shields.io/badge/arXiv-2612.19976-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white&amp;labelColor=1E232C" alt="arXiv:2612.19976"></a>
  <a href="https://huggingface.co/papers/2612.19976"><img src="https://img.shields.io/badge/HF_Daily_Paper-2612.19976-FFD21E?style=flat&amp;logo=huggingface&amp;logoColor=white&amp;labelColor=1E232C" alt="Hugging Face Daily Paper: 2612.19976"></a>
  <a href="https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge-link?eval=53152"><img src="https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge.svg?eval=53152&amp;live=1" alt="Papers with Code: SOTA on Typed Decisions"></a>
  <a href="https://huggingface.co/spaces/Valen-Team/Valen-API"><img src="https://img.shields.io/badge/Playground-Try_Online-3964FE?style=flat&amp;labelColor=1E232C" alt="Playground: try online"></a>
  <a href="https://huggingface.co/datasets/Valen-Team/VisualDecisionBench"><img src="https://img.shields.io/badge/Dataset-VisualDecisionBench-3964FE?style=flat&amp;labelColor=1E232C" alt="VisualDecisionBench"></a>
  <a href="https://discord.gg/TcVX8ks7bw"><img src="https://img.shields.io/badge/Discord-Join-3964FE?style=flat&amp;logo=discord&amp;logoColor=white&amp;labelColor=1E232C" alt="Discord"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-555555?style=flat&amp;labelColor=1E232C" alt="Apache 2.0"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README_zh.md">简体中文</a> ·
  <a href="https://valen-team.github.io/valen/">Web Demo</a> ·
  <a href="https://arxiv.org/abs/2612.19976">Technical Report</a> ·
  <a href="https://valen-team.github.io/valen/docs/">Docs</a> ·
  <a href="https://valen-team.github.io/valen/cookbook/inference/">Cookbook</a> ·
  <a href="https://github.com/Valen-Team">by Valen Team ↗</a>
</p>

<p align="center">
  <sub>
    <a href="#introduction">Why Valen</a> ·
    <a href="#results">Benchmarks</a> ·
    <a href="#model-downloads">Models</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#community-projects">Community</a> ·
    <a href="#more-from-valen-team">Valen Ecosystem</a> ·
    <a href="#citation">Cite</a>
  </sub>
</p>

<a id="demos"></a>

<p align="center">
  <img src="assets/branding/hero-en.gif" alt="Valen-Decision-1.5: shared multimodal input to predicate, choice, score, and bbox outputs in a single forward pass." width="100%">
  <br>
  <sub><strong>Valen-Decision-1.5</strong> returns calibrated probabilities and bounding boxes in one forward pass · <a href="assets/demos/valen-decision-1.5-demo.mp4">Watch full image &amp; video demo (MP4) →</a></sub>
</p>

<details>
<summary>Video demos (Valen-Decision-1.5 &amp; 1.0)</summary>

<br>

<p align="center">
  <a href="assets/demos/valen-decision-1.5-demo.mp4"><img src="assets/demos/valen-decision-1.5-demo.gif" alt="Valen-Decision-1.5 video demo." width="82%"></a>
</p>

<table width="100%">
  <tr>
    <td align="center" valign="middle">
      <a href="assets/demos/Valen.mp4"><img src="assets/demos/valen-demo-preview.gif" alt="Valen-Decision-1.0 image and video decision demo. Click to watch the full video." height="280"></a><br>
      <b>Valen-Decision-1.0 · Image &amp; video</b>
    </td>
    <td align="center" valign="middle">
      <a href="assets/demos/valen-decision-1.0-games.mp4"><img src="assets/demos/valen-decision-1.0-games.gif" alt="Valen-Decision-1.0 game rollouts: Sokoban, Frozen Lake, Maze and Parkour Runner. Click to watch the full video." height="280"></a><br>
      <b>Valen-Decision-1.0 · Game rollouts</b>
    </td>
  </tr>
</table>

</details>

---

<a id="introduction"></a>

## Why Valen-Decision?

Software often needs a **fast, calibrated judgment**—routing a ticket, scoring a candidate action, screening a product image, or locating a UI element—without waiting for a generative LLM to write paragraphs of text and praying its JSON parses.

**Valen-Decision (万澜)** brings visual perception to System One decision-making. Built on [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B) with an interface inspired by [Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev), Valen-Decision-1.5 uses **block-bidirectional attention** and **dual output heads** so software can encode text, images, or video once and evaluate multiple typed questions in parallel:

- **Typed, calibrated outputs** — return exact probabilities and normalized coordinates natively instead of parsing free-form text.
- **Shared-state multi-question pass** — mix predicates, multiple-choice routing, ordinal scores, and bounding boxes in one request.
- **0.8B to 27B, edge to server** — run 0.8B locally via ONNX/WebGPU or GGUF on CPU, or serve up to 27B with SGLang and vLLM.

| Output type | What you ask | Native return fields |
| --- | --- | --- |
| `predicate` | Is a condition true? | `probability` (`0`–`1`) |
| `choice` | Which option fits best? | `choice`, candidate `probabilities` |
| `score` | How strong is a signal across ordered levels? | `score`, level `probabilities` |
| `bbox` | Where is the target in an image? | `bbox` (`[x1, y1, x2, y2]`), `point`, `confidence` |

---

<a id="results"></a>

## Benchmarks & Evaluation

Evaluated with [JevalKit](https://github.com/Valen-Team/JevalKit) and tracked on the [Jev Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index):

- **#1 of 83** on the Decision Index 0.4.1 public Vision track (**82.8**) and **#5** on the full Vision track including private sets (11 Nov 2026 snapshot) with **Valen-Decision-1.5-27B**.
- **89.9** on [VisualDecisionBench](https://huggingface.co/datasets/Valen-Team/VisualDecisionBench)-Image, **79.4** on TypedDecisions, **95.2** on JevAltBench, **97.2** on Procedural Typed Decisions, and **91.9** on ZhDecisionBench.
- **Calibrated routing out of the box**: pair probabilities with a "none of these" option to escalate uncertain or out-of-scope cases to humans—in a 200-ticket English benchmark, automatic acceptance of out-of-scope requests dropped from **8 to 1** ([reliability analysis](https://valen-team.github.io/valen/docs/evaluation/#reliability-title) · [routing cookbook](https://valen-team.github.io/valen/cookbook/routing/#unknown) · [try live →](https://valen-team.github.io/valen/?example=ticket)).

All five Valen-Decision-1.5 checkpoints on [Papers with Code · Typed Decisions](https://paperswithcode.co/benchmark/typed-decisions?task=decision-making):

- **27B:** [![Papers with Code: Valen-Decision-1.5-27B on Typed Decisions](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge.svg?eval=53152&live=1)](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge-link?eval=53152) · **9B:** [![Papers with Code: Valen-Decision-1.5-9B on Typed Decisions](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge.svg?eval=53310&live=1)](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge-link?eval=53310) · **4B:** [![Papers with Code: Valen-Decision-1.5-4B on Typed Decisions](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge.svg?eval=53311&live=1)](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge-link?eval=53311)
- **2B:** [![Papers with Code: Valen-Decision-1.5-2B on Typed Decisions](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge.svg?eval=53312&live=1)](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge-link?eval=53312) · **0.8B:** [![Papers with Code: Valen-Decision-1.5-0.8B on Typed Decisions](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge.svg?eval=53313&live=1)](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge-link?eval=53313)

<p align="center">
  <a href="assets/figures/evaluation-20261108/valen-decision-1.5-27b.png"><img src="assets/figures/evaluation-20261108/valen-decision-1.5-27b.png" alt="Valen-Decision-1.5-27B against WeMM-JEV-27B, Xing-VL2.0-Decision, Pplx-Decider, vLLM-SR d3-turbo and Amos 1 Large across eight benchmarks." width="100%"></a>
</p>

See [per-size results](https://valen-team.github.io/valen/docs/evaluation/#jev-decision-index) across 0.8B–27B.

<details>
<summary>Valen-Decision-1.0 evaluation results (0.8B / 2B / 4B)</summary>

<p align="center">
  <a href="assets/figures/evaluation-20261006/eval_v1.png"><img src="assets/figures/evaluation-20261006/eval_v1.png" alt="Valen VisualDecisionBench-Image accuracy by model size." width="100%"></a>
</p>
<p align="center">
  <a href="assets/figures/evaluation-20261006/video.png"><img src="assets/figures/evaluation-20261006/video.png" alt="Valen VisualDecisionBench-Video accuracy by model size." width="100%"></a>
</p>
<p align="center">
  <a href="assets/figures/evaluation-20261006/jevbench.png"><img src="assets/figures/evaluation-20261006/jevbench.png" alt="Valen public JevBench accuracy." width="100%"></a>
</p>

</details>

---

<a id="version-selection"></a>
<a id="model-downloads"></a>

## Models & Datasets

New to Valen? Try the [web demo](https://valen-team.github.io/valen/) or free API before downloading weights, or check [which version to choose](https://valen-team.github.io/valen/docs/models/).

| Valen-Decision-1.5 | Native / Transformers | ONNX Runtime | GGUF / llama.cpp |
| --- | --- | --- | --- |
| **0.8B** · Edge & browser | [🤗 0.8B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-0.8B) | [🤗 0.8B-ONNX](https://huggingface.co/Valen-Team/Valen-Decision-1.5-0.8B-ONNX) | [🤗 0.8B-GGUF](https://huggingface.co/Valen-Team/Valen-Decision-1.5-0.8B-GGUF) |
| **2B** · Balanced default | [🤗 2B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-2B) | [🤗 2B-ONNX](https://huggingface.co/Valen-Team/Valen-Decision-1.5-2B-ONNX) | [🤗 2B-GGUF](https://huggingface.co/Valen-Team/Valen-Decision-1.5-2B-GGUF) |
| **4B** · Visual & agent verifier | [🤗 4B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-4B) | [🤗 4B-ONNX](https://huggingface.co/Valen-Team/Valen-Decision-1.5-4B-ONNX) | [🤗 4B-GGUF](https://huggingface.co/Valen-Team/Valen-Decision-1.5-4B-GGUF) |
| **9B** · High accuracy | [🤗 9B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-9B) | [🤗 9B-ONNX](https://huggingface.co/Valen-Team/Valen-Decision-1.5-9B-ONNX) | [🤗 9B-GGUF](https://huggingface.co/Valen-Team/Valen-Decision-1.5-9B-GGUF) |
| **27B** · Flagship quality | [🤗 27B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-27B) | [🤗 27B-ONNX](https://huggingface.co/Valen-Team/Valen-Decision-1.5-27B-ONNX) | [🤗 27B-GGUF](https://huggingface.co/Valen-Team/Valen-Decision-1.5-27B-GGUF) |

**Datasets:** [VisualDecisionBench](https://huggingface.co/datasets/Valen-Team/VisualDecisionBench) (Image & Video evaluation) · [General 100k](https://huggingface.co/datasets/Valen-Team/Valen-Training-General-100k) · [General 5k](https://huggingface.co/datasets/Valen-Team/Valen-Eval-General-5k) · [Sokoban](https://huggingface.co/datasets/Valen-Team/Valen-Eval-Game)

<details>
<summary>Earlier releases (Valen-Decision-1.0 &amp; Valen-Preview-0923)</summary>

| Model | Native / Transformers | ONNX Runtime | GGUF |
| --- | --- | --- | --- |
| Valen-Decision-1.0 0.8B | [🤗 Valen-0.8B](https://huggingface.co/Valen-Team/Valen-0.8B) | [🤗 Valen-0.8B-ONNX](https://huggingface.co/Valen-Team/Valen-0.8B-ONNX) | [🤗 Valen-0.8B-GGUF](https://huggingface.co/Valen-Team/Valen-0.8B-GGUF) |
| Valen-Decision-1.0 2B | [🤗 Valen-2B](https://huggingface.co/Valen-Team/Valen-2B) | [🤗 Valen-2B-ONNX](https://huggingface.co/Valen-Team/Valen-2B-ONNX) | [🤗 Valen-2B-GGUF](https://huggingface.co/Valen-Team/Valen-2B-GGUF) |
| Valen-Decision-1.0 4B | [🤗 Valen-4B](https://huggingface.co/Valen-Team/Valen-4B) | [🤗 Valen-4B-ONNX](https://huggingface.co/Valen-Team/Valen-4B-ONNX) | [🤗 Valen-4B-GGUF](https://huggingface.co/Valen-Team/Valen-4B-GGUF) |
| Valen-Preview-0923 | [🤗 Valen-Preview-0923](https://huggingface.co/Valen-Team/Valen-Preview-0923) | — | — |

</details>

---

<a id="quick-start"></a>
<a id="api-usage"></a>

## Quick Start

### 1. Call the free API (no GPU or API key required)

```bash
python -m pip install requests
```

```python
import requests

response = requests.post(
    "https://api.valen-team.workers.dev/v1/decisions",
    headers={"Origin": "https://valen-team.github.io"},
    json={
        "model": "valen-2b",
        "input": "Please send my order to my new address.",
        "questions": [{
            "name": "address_change",
            "type": "predicate",
            "instructions": "Is the user requesting a delivery address change?",
        }],
        "temperature": 1.0,
    },
    timeout=120,
)
response.raise_for_status()
print(response.json()["answers"][0]["probability"])  # 0 to 1
```

<details>
<summary>Choice, score, bbox image grounding, and higher-quota API</summary>

Replace `questions[0]` for `choice` or `score`:

```json
{
  "name": "part",
  "type": "choice",
  "instructions": "Which part of the order does the user want to change?",
  "choices": [
    {"value": "address", "description": "Delivery address"},
    {"value": "quantity", "description": "Item quantity"}
  ]
}
```

```json
{
  "name": "intent",
  "type": "score",
  "instructions": "Rate the user's intent to change the order.",
  "levels": [
    {"label": "Low", "description": "No request to change the order"},
    {"label": "Medium", "description": "Asks whether a change is possible"},
    {"label": "High", "description": "Explicitly requests a change"}
  ]
}
```

For `bbox` grounding (`valen-0.8b`, `valen-2b`, or `valen-4b` on the hosted API), send an `input_image` data URL:

```bash
curl -fL https://valen-team.github.io/cookbook/code/media/mug-counter.jpg -o mug-counter.jpg
```

```python
import base64, requests

with open("mug-counter.jpg", "rb") as f:
    image_url = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("ascii")

response = requests.post(
    "https://api.valen-team.workers.dev/v1/decisions",
    headers={"Origin": "https://valen-team.github.io"},
    json={
        "model": "valen-2b",
        "input": [{"role": "user", "content": [{"type": "input_image", "image_url": image_url}]}],
        "questions": [{"name": "mug", "type": "bbox", "instructions": "The blue mug."}],
    },
    timeout=120,
)
response.raise_for_status()
ans = response.json()["answers"][0]
print(ans["bbox"], ans["point"], ans["confidence"])
# [0.2828, 0.2748, 0.8247, 0.7727] [0.5537, 0.5238] 0.9027
```

For batch workloads or higher quotas, email [liuziyu77@sjtu.edu.cn](mailto:liuziyu77@sjtu.edu.cn) with your use case and expected volume. Once approved, switch to `https://llm-proxy.openxxlab.com/v1/decisions` with `Authorization: Bearer $VALEN_API_KEY`. See [API reference](https://valen-team.github.io/valen/docs/api/), [bbox docs](https://valen-team.github.io/valen/docs/locate/), and [data handling](https://valen-team.github.io/valen/docs/api/#data-handling).

</details>

<a id="onnx-sdk"></a>

### 2. Run locally with ONNX Runtime (no PyTorch required)

```bash
python -m pip install "valen-sdk[onnx]==0.5.1"
```

```python
from valen_sdk import Valen

with Valen.local("Valen-Team/Valen-Decision-1.5-0.8B-ONNX", variant="fp32") as client:
    result = client.decisions(
        input="Please send my order to my new address.",
        questions=[{
            "name": "change_address",
            "type": "predicate",
            "instructions": "Is the customer requesting a delivery address change?",
        }],
    )
    print(result.by_name("change_address").probability)
```

Use `q8-mlp` for lower memory, `cuda-fp16` for CUDA, `web-portable` for browser WebGPU, and [`Valen.llm()`](https://valen-team.github.io/valen/docs/local/#compare-with-an-llm) to benchmark GPT, Claude, or Gemini on the exact same questions.

### 3. Deploy, evaluate, or fine-tune anywhere

| Target | Starting point |
| --- | --- |
| **SDKs & workflow plugins** | [Python SDK](https://github.com/Valen-Team/valen-sdk-python) · [JS / TS SDK (Node & WebGPU)](https://github.com/Valen-Team/valen-sdk-js) · [C++ integration](https://github.com/Valen-Team/valen-sdk-cpp) · [n8n / LangChain / Coze](https://github.com/Valen-Team/valen-integrations) |
| **Local CPU / GGUF server** | [GGUF runtime guide](serving/gguf/README.md) |
| **GPU HTTP serving** | [SGLang image & plugin](serving/sglang/README.md) · [vLLM image & plugin](serving/vllm/README.md) |
| **Native PyTorch & training** | [Transformers guide](#transformers) · [SFT / LoRA & RLCD training](https://valen-team.github.io/valen/docs/training/) · [Domain fine-tuning cookbook](https://valen-team.github.io/valen/cookbook/adapt/#training) |
| **Coding agent skill** | `claude plugin marketplace add Valen-Team/skills && claude plugin install valen@valen-team` · `npx skills add Valen-Team/skills --skill valen` |

<details>
<summary>Copy-paste commands: Transformers, SGLang, vLLM, and VisualDecisionBench evaluation</summary>

#### Transformers

```bash
python -m pip install torch torchvision transformers pillow av
```

```python
import torch
from transformers import AutoModel

model = (
    AutoModel.from_pretrained(
        "Valen-Team/Valen-Decision-1.5-2B",
        trust_remote_code=True,
        dtype="auto",
        attn_implementation="sdpa",
    )
    .to("cuda")
    .eval()
)
torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = False

answer = model.predict(
    {
        "input": "A cat is sitting on the sofa.",
        "questions": [
            {"name": "on_sofa", "type": "predicate", "instructions": "The cat is on the sofa."}
        ],
    },
    execution="shared_state",
    temperature=1.0,
)
print(answer["answers"])
```

#### SGLang & vLLM GPU HTTP servers

Both expose `/v1/decisions` and `/v1/systemone` with native decision and bbox heads ([SGLang docs](https://valen-team.github.io/valen/docs/deploy/backends/#sglang) · [vLLM docs](https://valen-team.github.io/valen/docs/deploy/backends/#vllm)).

```bash
# SGLang (Linux x86-64, NVIDIA GPU with FlashAttention-3 support)
docker buildx build --platform linux/amd64 --load -t valen-sglang:0.1.0-dev3 -f serving/sglang/docker/Dockerfile .
docker run --rm --gpus device=0 --ipc=host -p 127.0.0.1:30000:30000 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  valen-sglang:0.1.0-dev3 \
  --model-path Valen-Team/Valen-Decision-1.5-2B --served-model-name valen \
  --dtype bfloat16 --host 0.0.0.0 --port 30000

# vLLM (Linux x86-64, NVIDIA GPU)
docker buildx build --platform linux/amd64 --load -t valen-vllm:0.1.0-dev2 -f serving/vllm/docker/Dockerfile .
docker run --rm --gpus device=0 --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  valen-vllm:0.1.0-dev2 \
  --model-path Valen-Team/Valen-Decision-1.5-2B --served-model-name valen \
  --host 0.0.0.0 --port 8000
```

#### Evaluate VisualDecisionBench

```bash
hf download Valen-Team/VisualDecisionBench --repo-type dataset --local-dir data/VisualDecisionBench
python data/VisualDecisionBench/unpack_assets.py
python -m evaluation.visualdecisionbench.evaluate \
  --model Valen-Team/Valen-Decision-1.5-2B --data data/VisualDecisionBench \
  --output output/visualdecisionbench
```

</details>

---

<a id="news"></a>

## News

- **2026-12-12** — Published the [Valen-Decision-1.5 Technical Report](https://arxiv.org/abs/2612.19976) ([PDF](https://arxiv.org/pdf/2612.19976) · [HF Daily Paper](https://huggingface.co/papers/2612.19976)), detailing block-bidirectional dual-head architecture, 0.8B–27B scaling, calibration, and visual grounding.
- **2026-11-10** — Released Valen-Decision-1.5 GGUFs (0.8B–27B) with [GGUF runtime 0.2.0](https://github.com/Valen-Team/Valen/releases/tag/gguf-runtime-v0.2.0), adding image input and `bbox` support on Valen-patched llama.cpp.
- **2026-11-09** — Released [Valen-Decision-1.5](https://valen-team.github.io/blog/valen-decision-1.5/) (0.8B to 27B) with dual heads for decision probabilities and bounding boxes in one forward pass, adapting block-bidirectional attention from [Base Labs](https://labs.baseten.co/articles/mammoth-1-and-elephant-1-frontier-decision-models) following [#40](https://github.com/Valen-Team/Valen/issues/40).
- **2026-10-29** — Added `Valen.llm()` in the [Python SDK](https://github.com/Valen-Team/valen-sdk-python#compare-with-an-llm), shipped the [Valen agent skill](https://github.com/Valen-Team/skills) with [`llms.txt`](https://valen-team.github.io/llms.txt) and [OpenAPI spec](https://valen-team.github.io/openapi.json), and added LLM baselines to [JevalKit](https://github.com/Valen-Team/JevalKit).

<details>
<summary>Earlier releases</summary>

- **2026-10-26** — Qualified F32/Q8_0 GGUFs released for Valen-Decision-1.0 with Valen-patched llama.cpp and Ollama.
- **2026-10-25** — Modular ONNX models (0.8B / 2B / 4B) and Python, JS/TS, and C++ SDKs released.
- **2026-10-21** — [Web demo](https://valen-team.github.io/valen/), [bilingual documentation](https://valen-team.github.io/valen/docs/), and free no-key decision API launched.

Full history in [CHANGELOG.md](CHANGELOG.md).

</details>

---

<a id="community-projects"></a>

## Community Projects

Built by researchers and engineers using Valen models and datasets. Open an [issue](https://github.com/Valen-Team/Valen/issues) to add yours.

| Project | Area | Highlights |
| --- | --- | --- |
| [Jev-ToM](https://github.com/HKUST-KnowComp/Jev-ToM) | Research evaluation | Evaluates Valen on Theory of Mind benchmarks ([arXiv:2610.18610](https://arxiv.org/abs/2610.18610)). |
| [vLLM Jev](https://github.com/mode-io/vllm-jev) | Model serving | Serves Valen for text, image, and short-video decisions on Linux and macOS ([supported models](https://github.com/mode-io/vllm-jev#supported-models)). |
| [System1-Omni](https://github.com/InferMatrixLab/system1-omni) | Reference serving | [Python worker](https://github.com/InferMatrixLab/system1-omni/blob/main/recipe/valen/reference.md) for text and single-image Valen requests. |
| [JevLight](https://github.com/usail-hkust/JevLight) | Simulation | Traffic-signal simulation using [Valen-2B configurations](https://github.com/usail-hkust/JevLight/tree/main/config/valen-2b). |
| [reflex](https://github.com/ptlnextdoor/reflex) | Experiments | [Valen-0.8B reference and MLX experiments](https://github.com/ptlnextdoor/reflex/blob/main/bench/infer/RESULTS.md) on synthetic game frames. |
| [LLM2Jev](https://github.com/Yinsongxu/LLM2Jev) | Evaluation | Single-step Sokoban evaluation with [Valen-Eval-Game](https://github.com/Yinsongxu/LLM2Jev#valen-eval-game). |
| [tasksource](https://github.com/sileod/tasksource) | Dataset adaptation | Repackages Valen game tasks into typed decisions ([data audit](https://github.com/sileod/tasksource/blob/main/docs/jev/audits/game-expansion-audit.md)). |

---

<a id="more-from-valen-team"></a>

## More from Valen Team

[Valen Team](https://github.com/Valen-Team) (万澜) builds an open-source stack for fast decisions and self-evolving agents—spanning **decision models**, **trajectory infrastructure**, and **everyday desktop agents**.

<div align="center">
<table>
  <tr>
    <td width="50%" valign="top" align="center">
      <a href="https://github.com/Valen-Team/Roller"><img src="https://raw.githubusercontent.com/Valen-Team/.github/main/profile/assets/project-roller.svg" width="280" alt="Roller"></a><br>
      <strong><a href="https://github.com/Valen-Team/Roller">Roller →</a></strong><br>
      Collect trajectories across 8 agent harnesses and 10 benchmarks, grade runs, and export SFT or Hugging Face datasets.
    </td>
    <td width="50%" valign="top" align="center">
      <a href="https://github.com/Valen-Team/valen-skydive"><img src="https://raw.githubusercontent.com/Valen-Team/.github/main/profile/assets/project-skydive.svg" width="280" alt="Valen Skydive"></a><br>
      <strong><a href="https://github.com/Valen-Team/valen-skydive">Valen Skydive →</a></strong><br>
      See Valen-Decision 4B in action as the second-brain click verifier inside our interruptible desktop AI assistant.
    </td>
  </tr>
</table>
</div>

<p align="center">
  <a href="https://github.com/Valen-Team"><img src="https://img.shields.io/badge/Follow-%40Valen--Team-3964FE?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="Follow @Valen-Team on GitHub"></a>
  <br>
  <sub>Follow <strong>Valen Team</strong> on GitHub for new open-weight decision models, agent benchmarks, and desktop AI releases.</sub>
</p>

---

<a id="contributions"></a>

## Contributing & Community

**[Quick feedback](https://github.com/Valen-Team/Valen/issues/new?template=feedback.yml)** Share a difficult decision, an unexpected prediction or a benchmark result. A few words in English or Chinese are enough.

**Want to contribute?** [Browse available tasks](https://github.com/Valen-Team/Valen/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22ready+for+PR%22) or [propose a change](https://github.com/Valen-Team/Valen/issues/new?template=feature_request.yml). [Claim an issue](CONTRIBUTING.md#issue-first) marked `ready for PR` and wait for assignment before opening a PR.

[Report a bug](https://github.com/Valen-Team/Valen/issues/new?template=bug_report.yml) · [Report a security or privacy concern privately](SECURITY.md) · [Discord](https://discord.gg/TcVX8ks7bw) · [WeChat](https://valen-team.github.io/community/)

<a id="contributors"></a>
<a href="https://github.com/Valen-Team/Valen/tree/contributor-cards">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Valen-Team/Valen/contributor-cards/contributors-en-dark.svg">
    <img src="https://raw.githubusercontent.com/Valen-Team/Valen/contributor-cards/contributors-en-light.svg" width="1080" alt="Valen contributors">
  </picture>
</a>

<details>
<summary>Contributor profiles</summary>

[View the latest contributor profiles](https://github.com/Valen-Team/Valen/tree/contributor-cards)

<!-- profiles:start -->

[@Liuziyu77](https://github.com/Liuziyu77) · [@yph22](https://github.com/yph22) · [@SYuan03](https://github.com/SYuan03) · [@dexhunter](https://github.com/dexhunter) · [@yuhangzang](https://github.com/yuhangzang) · [@n24q02m](https://github.com/n24q02m)

<!-- profiles:end -->

</details>

---

<a id="license-and-acknowledgments"></a>

## License & Acknowledgements

Code is released under [Apache 2.0](LICENSE). Base models and source datasets retain their respective licenses. Built on [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B), with the decision interface inspired by [TypeSafe's Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev).

<a id="citation"></a>

## Citation

If Valen-Decision helps your research or engineering work, please cite our technical report ([arXiv:2612.19976](https://arxiv.org/abs/2612.19976) · [HF Daily Paper](https://huggingface.co/papers/2612.19976)):

```bibtex
@article{valen2026decision15,
  title   = {Valen-Decision-1.5 Technical Report},
  author  = {{Valen Team}},
  journal = {arXiv preprint arXiv:2612.19976},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.19976}
}
```
