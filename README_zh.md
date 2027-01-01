<p align="center">
  <img src="assets/branding/valen-mark-white.png" alt="Valen" width="104">
</p>

<h1 align="center">Valen-Decision</h1>

<p align="center"><strong>快速决策，持续进化。</strong></p>

<p align="center">
  多模态 System One 决策模型。输入文本、图像或视频，单次前向推理直接输出校准后的概率分布与目标坐标——无需生成冗长思维链，一次并发回答多个问题。
</p>

<p align="center">
  <a href="https://huggingface.co/collections/Valen-Team/valen-decision-15"><img src="https://img.shields.io/badge/Valen--Decision--1.5-0.8%2F2%2F4%2F9%2F27B-3964FE?style=flat&amp;labelColor=1E232C" alt="Valen-Decision-1.5: 0.8/2/4/9/27B"></a>
  <a href="https://arxiv.org/abs/2612.19976"><img src="https://img.shields.io/badge/arXiv-2612.19976-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white&amp;labelColor=1E232C" alt="arXiv:2612.19976"></a>
  <a href="https://huggingface.co/papers/2612.19976"><img src="https://img.shields.io/badge/HF_Daily_Paper-2612.19976-FFD21E?style=flat&amp;logo=huggingface&amp;logoColor=white&amp;labelColor=1E232C" alt="Hugging Face Daily Paper: 2612.19976"></a>
  <a href="https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge-link?eval=53152"><img src="https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge.svg?eval=53152&amp;live=1" alt="Papers with Code: SOTA on Typed Decisions"></a>
  <a href="https://huggingface.co/spaces/Valen-Team/Valen-API"><img src="https://img.shields.io/badge/Playground-%E5%9C%A8%E7%BA%BF%E4%BD%93%E9%AA%8C-3964FE?style=flat&amp;labelColor=1E232C" alt="Playground：在线体验"></a>
  <a href="https://huggingface.co/datasets/Valen-Team/VisualDecisionBench"><img src="https://img.shields.io/badge/Dataset-VisualDecisionBench-3964FE?style=flat&amp;labelColor=1E232C" alt="VisualDecisionBench"></a>
  <a href="https://discord.gg/TcVX8ks7bw"><img src="https://img.shields.io/badge/Discord-%E5%8A%A0%E5%85%A5%E4%BA%A4%E6%B5%81-3964FE?style=flat&amp;logo=discord&amp;logoColor=white&amp;labelColor=1E232C" alt="Discord"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-555555?style=flat&amp;labelColor=1E232C" alt="Apache 2.0"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong> ·
  <a href="https://valen-team.github.io/zh-Hans/valen/">在线体验</a> ·
  <a href="https://arxiv.org/abs/2612.19976">技术报告</a> ·
  <a href="https://valen-team.github.io/zh-Hans/valen/docs/">完整文档</a> ·
  <a href="https://valen-team.github.io/zh-Hans/valen/cookbook/inference/">Cookbook</a> ·
  <a href="https://github.com/Valen-Team">by Valen Team ↗</a>
</p>

<p align="center">
  <sub>
    <a href="#简介">核心特性</a> ·
    <a href="#实验结果">评测结果</a> ·
    <a href="#模型下载">模型与数据集</a> ·
    <a href="#快速开始">快速开始</a> ·
    <a href="#community-projects">社区项目</a> ·
    <a href="#more-from-valen-team">Valen 生态</a> ·
    <a href="#引用">引用</a>
  </sub>
</p>

<a id="演示"></a>

<p align="center">
  <img src="assets/branding/hero-zh.gif" alt="Valen-Decision-1.5：共享多模态输入，一次前向同时输出判断概率、分类选择、评分与目标定位框。" width="100%">
  <br>
  <sub><strong>Valen-Decision-1.5</strong> 一次前向传播并发返回校准概率与目标定位框 · <a href="assets/demos/valen-decision-1.5-demo.mp4">观看完整图像与视频演示（MP4）→</a></sub>
</p>

<details>
<summary>展开查看视频演示（Valen-Decision-1.5 与 1.0）</summary>

<br>

<p align="center">
  <a href="assets/demos/valen-decision-1.5-demo.mp4"><img src="assets/demos/valen-decision-1.5-demo.gif" alt="Valen-Decision-1.5 实测视频演示。" width="82%"></a>
</p>

<table width="100%">
  <tr>
    <td align="center" valign="middle">
      <a href="assets/demos/Valen.mp4"><img src="assets/demos/valen-demo-preview.gif" alt="Valen-Decision-1.0 图像与视频决策演示，点击观看完整视频。" height="280"></a><br>
      <b>Valen-Decision-1.0 · 图像与视频决策</b>
    </td>
    <td align="center" valign="middle">
      <a href="assets/demos/valen-decision-1.0-games.mp4"><img src="assets/demos/valen-decision-1.0-games.gif" alt="Valen-Decision-1.0 游戏决策演示，点击观看完整视频。" height="280"></a><br>
      <b>Valen-Decision-1.0 · 游戏决策</b>
    </td>
  </tr>
</table>

</details>

---

<a id="简介"></a>

## 为什么需要 Valen-Decision？

在工单分流、候选动作打分、商品图质检或界面点击定位等场景中，程序需要的是**快速、可校准的确定性判断**——而不是等通用大模型吐出大段文字，再提心吊胆地解析 JSON。

**Valen-Decision（万澜）** 将视觉感知引入 System One 决策。模型基于 [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B)，决策接口受 [Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) 启发；Valen-Decision-1.5 采用**分块双向注意力**与**双输出头**设计，一次编码文本、图像或视频即可并行作答多道不同类型的问题：

- **原生结构化与概率校准** — 直接输出可设阈值的概率分布和归一化坐标，告别脆弱的文本后处理。
- **共享状态、多题并发** — 在同一请求中混合判断、多选、评分与目标定位（`bbox`），共享上下文编码开销。
- **0.8B 到 27B 全谱系落地** — 0.8B 可经 ONNX/WebGPU 跑在浏览器或 GGUF 跑在 CPU，27B 可经 SGLang / vLLM 部署高吞吐服务。

| 原生输出类型 | 解决什么问题 | 核心返回字段 |
| --- | --- | --- |
| `predicate` | 某项条件是否成立？ | `probability`（`0`–`1`） |
| `choice` | 哪一个候选项最匹配？ | `choice`、各候选 `probabilities` |
| `score` | 在有序档位上意愿/强度如何？ | `score`、各档位 `probabilities` |
| `bbox` | 目标位于画面的什么位置？ | `bbox`（`[x1, y1, x2, y2]`）、`point`、`confidence` |

---

<a id="实验结果"></a>

## 评测表现

模型使用 [JevalKit](https://github.com/Valen-Team/JevalKit) 评测，并已接入 [Jev Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index)：

- **Decision Index 0.4.1 公开视觉榜第 1 / 83**（**82.8**），计入私有测试集的视觉总分第 5（2026 年 11 月 11 日榜单）——由 **Valen-Decision-1.5-27B** 取得。
- 在 [VisualDecisionBench](https://huggingface.co/datasets/Valen-Team/VisualDecisionBench)-Image 取得 **89.9**，TypedDecisions **79.4**，JevAltBench **95.2**，Procedural Typed Decisions **97.2**，ZhDecisionBench **91.9**。
- **开箱可用的概率分流**：在候选项中加入“都不适用”，并用验证集校准阈值后，可将低置信度与越界请求自动转人工——在 200 条英文工单实测中，越界请求被错误自动放行的数量从 **8 条降至 1 条**（[可靠性分析](https://valen-team.github.io/zh-Hans/valen/docs/evaluation/#reliability-title) · [分流实战 Cookbook](https://valen-team.github.io/zh-Hans/valen/cookbook/routing/#unknown) · [在线试用 →](https://valen-team.github.io/zh-Hans/valen/?example=ticket)）。

Valen-Decision-1.5 全部五个尺寸均已收录至 [Papers with Code · Typed Decisions](https://paperswithcode.co/benchmark/typed-decisions?task=decision-making)：

- **27B：** [![Papers with Code: Valen-Decision-1.5-27B on Typed Decisions](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge.svg?eval=53152&live=1)](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge-link?eval=53152) · **9B：** [![Papers with Code: Valen-Decision-1.5-9B on Typed Decisions](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge.svg?eval=53310&live=1)](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge-link?eval=53310) · **4B：** [![Papers with Code: Valen-Decision-1.5-4B on Typed Decisions](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge.svg?eval=53311&live=1)](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge-link?eval=53311)
- **2B：** [![Papers with Code: Valen-Decision-1.5-2B on Typed Decisions](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge.svg?eval=53312&live=1)](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge-link?eval=53312) · **0.8B：** [![Papers with Code: Valen-Decision-1.5-0.8B on Typed Decisions](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge.svg?eval=53313&live=1)](https://paperswithcode.co/api/v1/papers/2612.19976/leaderboard-badge-link?eval=53313)

<p align="center">
  <a href="assets/figures/evaluation-20261108/valen-decision-1.5-27b.png"><img src="assets/figures/evaluation-20261108/valen-decision-1.5-27b.png" alt="Valen-Decision-1.5-27B 在八项评测中与主流决策模型的对比结果。" width="100%"></a>
</p>

查看 0.8B–27B [各尺寸详细成绩](https://valen-team.github.io/zh-Hans/valen/docs/evaluation/#jev-decision-index)。

<details>
<summary>Valen-Decision-1.0 评测结果（0.8B / 2B / 4B）</summary>

<p align="center">
  <a href="assets/figures/evaluation-20261006/eval_v1.png"><img src="assets/figures/evaluation-20261006/eval_v1.png" alt="Valen VisualDecisionBench-Image 各尺寸准确率。" width="100%"></a>
</p>
<p align="center">
  <a href="assets/figures/evaluation-20261006/video.png"><img src="assets/figures/evaluation-20261006/video.png" alt="Valen VisualDecisionBench-Video 各尺寸准确率。" width="100%"></a>
</p>
<p align="center">
  <a href="assets/figures/evaluation-20261006/jevbench.png"><img src="assets/figures/evaluation-20261006/jevbench.png" alt="Valen 公开 JevBench 准确率。" width="100%"></a>
</p>

</details>

---

<a id="version-selection"></a>
<a id="模型下载"></a>

## 模型与数据集

首次上手可直接通过[网页演示](https://valen-team.github.io/zh-Hans/valen/)或免费 API 试用，也可先看[版本选择指南](https://valen-team.github.io/zh-Hans/valen/docs/models/)。

| Valen-Decision-1.5 | 原生权重 / Transformers | ONNX Runtime | GGUF / llama.cpp |
| --- | --- | --- | --- |
| **0.8B** · 端侧与浏览器 | [🤗 0.8B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-0.8B) | [🤗 0.8B-ONNX](https://huggingface.co/Valen-Team/Valen-Decision-1.5-0.8B-ONNX) | [🤗 0.8B-GGUF](https://huggingface.co/Valen-Team/Valen-Decision-1.5-0.8B-GGUF) |
| **2B** · 均衡默认款 | [🤗 2B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-2B) | [🤗 2B-ONNX](https://huggingface.co/Valen-Team/Valen-Decision-1.5-2B-ONNX) | [🤗 2B-GGUF](https://huggingface.co/Valen-Team/Valen-Decision-1.5-2B-GGUF) |
| **4B** · 视觉与 Agent 复核 | [🤗 4B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-4B) | [🤗 4B-ONNX](https://huggingface.co/Valen-Team/Valen-Decision-1.5-4B-ONNX) | [🤗 4B-GGUF](https://huggingface.co/Valen-Team/Valen-Decision-1.5-4B-GGUF) |
| **9B** · 高精度 | [🤗 9B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-9B) | [🤗 9B-ONNX](https://huggingface.co/Valen-Team/Valen-Decision-1.5-9B-ONNX) | [🤗 9B-GGUF](https://huggingface.co/Valen-Team/Valen-Decision-1.5-9B-GGUF) |
| **27B** · 旗舰效果 | [🤗 27B](https://huggingface.co/Valen-Team/Valen-Decision-1.5-27B) | [🤗 27B-ONNX](https://huggingface.co/Valen-Team/Valen-Decision-1.5-27B-ONNX) | [🤗 27B-GGUF](https://huggingface.co/Valen-Team/Valen-Decision-1.5-27B-GGUF) |

**公开数据集：** [VisualDecisionBench](https://huggingface.co/datasets/Valen-Team/VisualDecisionBench)（图像与视频评测） · [General 100k](https://huggingface.co/datasets/Valen-Team/Valen-Training-General-100k) · [General 5k](https://huggingface.co/datasets/Valen-Team/Valen-Eval-General-5k) · [Sokoban](https://huggingface.co/datasets/Valen-Team/Valen-Eval-Game)

<details>
<summary>历史版本权重（Valen-Decision-1.0 与 Valen-Preview-0923）</summary>

| 模型 | 原生权重 / Transformers | ONNX Runtime | GGUF |
| --- | --- | --- | --- |
| Valen-Decision-1.0 0.8B | [🤗 Valen-0.8B](https://huggingface.co/Valen-Team/Valen-0.8B) | [🤗 Valen-0.8B-ONNX](https://huggingface.co/Valen-Team/Valen-0.8B-ONNX) | [🤗 Valen-0.8B-GGUF](https://huggingface.co/Valen-Team/Valen-0.8B-GGUF) |
| Valen-Decision-1.0 2B | [🤗 Valen-2B](https://huggingface.co/Valen-Team/Valen-2B) | [🤗 Valen-2B-ONNX](https://huggingface.co/Valen-Team/Valen-2B-ONNX) | [🤗 Valen-2B-GGUF](https://huggingface.co/Valen-Team/Valen-2B-GGUF) |
| Valen-Decision-1.0 4B | [🤗 Valen-4B](https://huggingface.co/Valen-Team/Valen-4B) | [🤗 Valen-4B-ONNX](https://huggingface.co/Valen-Team/Valen-4B-ONNX) | [🤗 Valen-4B-GGUF](https://huggingface.co/Valen-Team/Valen-4B-GGUF) |
| Valen-Preview-0923 | [🤗 Valen-Preview-0923](https://huggingface.co/Valen-Team/Valen-Preview-0923) | — | — |

</details>

---

<a id="快速开始"></a>
<a id="api-usage"></a>

## 快速开始

### 1. 调用免费 API（无需 GPU 与 API Key）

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
        "input": "请把订单寄到我的新地址。",
        "questions": [{
            "name": "address_change",
            "type": "predicate",
            "instructions": "用户是否要求更改收货地址？",
        }],
        "temperature": 1.0,
    },
    timeout=120,
)
response.raise_for_status()
print(response.json()["answers"][0]["probability"])  # 条件成立的概率（0–1）
```

<details>
<summary>展开查看 choice、score、bbox 图像定位与更高额度接口</summary>

将 `questions[0]` 替换为选择或评分题：

```json
{
  "name": "part",
  "type": "choice",
  "instructions": "用户希望修改订单的哪一项？",
  "choices": [
    {"value": "address", "description": "收货地址"},
    {"value": "quantity", "description": "商品数量"}
  ]
}
```

```json
{
  "name": "intent",
  "type": "score",
  "instructions": "评估用户修改订单的意愿强度。",
  "levels": [
    {"label": "低", "description": "未提出修改要求"},
    {"label": "中", "description": "询问能否修改"},
    {"label": "高", "description": "明确要求修改"}
  ]
}
```

托管 API 支持使用 `valen-0.8b`、`valen-2b`、`valen-4b` 回答图片 `bbox` 定位问题：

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

需要批量调用或更高额度，请邮件联系 [liuziyu77@sjtu.edu.cn](mailto:liuziyu77@sjtu.edu.cn) 说明用途与预计调用量；获批后将接口切换为 `https://llm-proxy.openxxlab.com/v1/decisions` 并传入 `Authorization: Bearer $VALEN_API_KEY`。详见 [API 文档](https://valen-team.github.io/zh-Hans/valen/docs/api/)、[bbox 问题指南](https://valen-team.github.io/zh-Hans/valen/docs/locate/) 与 [数据处理说明](https://valen-team.github.io/zh-Hans/valen/docs/api/#data-handling)。

</details>

<a id="onnx-sdk"></a>

### 2. 用 ONNX Runtime 本地推理（无需 PyTorch）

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

可选 `q8-mlp` 降低内存、`cuda-fp16` 启用 CUDA、`web-portable` 跑在浏览器 WebGPU，或用 [`Valen.llm()`](https://valen-team.github.io/zh-Hans/valen/docs/local/#compare-with-an-llm) 在同一套问题上与 GPT / Claude / Gemini 直接对比效果与延迟。

### 3. 按场景选择部署、评测与微调路径

| 使用场景 | 推荐入口 |
| --- | --- |
| **多语言 SDK 与工作流** | [Python SDK](https://github.com/Valen-Team/valen-sdk-python) · [JS / TS SDK（Node 与 WebGPU）](https://github.com/Valen-Team/valen-sdk-js) · [C++ 集成](https://github.com/Valen-Team/valen-sdk-cpp) · [n8n / LangChain / Coze](https://github.com/Valen-Team/valen-integrations/blob/main/README_zh.md) |
| **本地 CPU / GGUF 服务** | [GGUF 运行指南](serving/gguf/README.md) |
| **GPU HTTP 服务** | [SGLang 镜像与插件](serving/sglang/README_zh.md) · [vLLM 镜像与插件](serving/vllm/README_zh.md) |
| **原生 PyTorch 与微调** | [Transformers 指南](#transformers-原生推理) · [SFT / LoRA 与 RLCD 训练](https://valen-team.github.io/zh-Hans/valen/docs/training/) · [领域微调实战](https://valen-team.github.io/zh-Hans/valen/cookbook/adapt/#training) |
| **编程 Agent Skill** | `claude plugin marketplace add Valen-Team/skills && claude plugin install valen@valen-team` · `npx skills add Valen-Team/skills --skill valen` |

<details>
<summary>展开查看常用命令：Transformers、SGLang、vLLM 与 VisualDecisionBench 复现</summary>

#### Transformers 原生推理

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

#### SGLang 与 vLLM GPU 服务

两者均通过 Valen 原生决策头与定位头暴露 `/v1/decisions` 与 `/v1/systemone`（[SGLang 文档](https://valen-team.github.io/zh-Hans/valen/docs/deploy/backends/#sglang) · [vLLM 文档](https://valen-team.github.io/zh-Hans/valen/docs/deploy/backends/#vllm)）。

```bash
# SGLang（Linux x86-64，支持 FlashAttention-3 的 NVIDIA GPU）
docker buildx build --platform linux/amd64 --load -t valen-sglang:0.1.0-dev3 -f serving/sglang/docker/Dockerfile .
docker run --rm --gpus device=0 --ipc=host -p 127.0.0.1:30000:30000 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  valen-sglang:0.1.0-dev3 \
  --model-path Valen-Team/Valen-Decision-1.5-2B --served-model-name valen \
  --dtype bfloat16 --host 0.0.0.0 --port 30000

# vLLM（Linux x86-64，NVIDIA GPU）
docker buildx build --platform linux/amd64 --load -t valen-vllm:0.1.0-dev2 -f serving/vllm/docker/Dockerfile .
docker run --rm --gpus device=0 --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  valen-vllm:0.1.0-dev2 \
  --model-path Valen-Team/Valen-Decision-1.5-2B --served-model-name valen \
  --host 0.0.0.0 --port 8000
```

#### 复现 VisualDecisionBench 评测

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

## 最新动态

- **2026-12-12** — 发布 [Valen-Decision-1.5 技术报告](https://arxiv.org/abs/2612.19976)（[PDF](https://arxiv.org/pdf/2612.19976) · [HF Daily Paper](https://huggingface.co/papers/2612.19976)），系统介绍分块双向注意力双头架构、0.8B–27B 缩放规律、概率校准与视觉定位评测。
- **2026-11-10** — 发布全尺寸（0.8B–27B）Valen-Decision-1.5 GGUF 与 [GGUF 运行时 0.2.0](https://github.com/Valen-Team/Valen/releases/tag/gguf-runtime-v0.2.0)，在补丁版 llama.cpp 上支持图像输入与 `bbox` 定位。
- **2026-11-09** — 发布 [Valen-Decision-1.5](https://valen-team.github.io/zh-Hans/blog/valen-decision-1.5/)（0.8B–27B），采纳 [#40](https://github.com/Valen-Team/Valen/issues/40) 建议适配 [Base Labs](https://labs.baseten.co/articles/mammoth-1-and-elephant-1-frontier-decision-models) 分块双向注意力，一次前向同时输出决策概率与定位框。
- **2026-10-29** — [Python SDK](https://github.com/Valen-Team/valen-sdk-python/blob/main/README_zh.md#与大模型对比) 新增 `Valen.llm()`；发布 [Valen agent skill](https://github.com/Valen-Team/skills)、[`llms.txt`](https://valen-team.github.io/zh-Hans/llms.txt) 与 [OpenAPI 规格](https://valen-team.github.io/openapi.json)；[JevalKit](https://github.com/Valen-Team/JevalKit) 新增主流大模型对比基线。

<details>
<summary>更早动态</summary>

- **2026-10-26** — 发布 Valen-Decision-1.0 F32/Q8_0 GGUF 及补丁版 llama.cpp / Ollama 方案。
- **2026-10-25** — 发布 0.8B / 2B / 4B 模块化 ONNX 模型与 Python、JS/TS、C++ SDK。
- **2026-10-21** — [官网聊天演示](https://valen-team.github.io/zh-Hans/valen/)、[中英文文档](https://valen-team.github.io/zh-Hans/valen/docs/)与免 Key 免费 API 上线。

完整版本记录见 [CHANGELOG.md](CHANGELOG.md)。

</details>

---

<a id="community-projects"></a>

## 社区项目

由社区研究者与开发者基于 Valen 模型和数据集构建的项目。欢迎提 [Issue](https://github.com/Valen-Team/Valen/issues) 收录你的工作。

| 项目 | 方向 | 简介 |
| --- | --- | --- |
| [Jev-ToM](https://github.com/HKUST-KnowComp/Jev-ToM) | 研究评测 | 在心智理论基准上评测 Valen（[arXiv:2610.18610](https://arxiv.org/abs/2610.18610)）。 |
| [vLLM Jev](https://github.com/mode-io/vllm-jev) | 模型部署 | 在 Linux / macOS 上提供 Valen 文本、图片与短视频决策服务（[支持模型](https://github.com/mode-io/vllm-jev#supported-models)）。 |
| [System1-Omni](https://github.com/InferMatrixLab/system1-omni) | 参考服务 | 面向文本与单图 Valen 请求的 [Python worker](https://github.com/InferMatrixLab/system1-omni/blob/main/recipe/valen/reference.md)。 |
| [JevLight](https://github.com/usail-hkust/JevLight) | 仿真 | 集成 [Valen-2B 配置](https://github.com/usail-hkust/JevLight/tree/main/config/valen-2b)的交通信号仿真项目。 |
| [reflex](https://github.com/ptlnextdoor/reflex) | 模型实验 | 基于合成游戏画面的 [Valen-0.8B 参考与 MLX 实验](https://github.com/ptlnextdoor/reflex/blob/main/bench/infer/RESULTS.md)。 |
| [LLM2Jev](https://github.com/Yinsongxu/LLM2Jev) | 数据集评测 | 使用 [Valen-Eval-Game](https://github.com/Yinsongxu/LLM2Jev#valen-eval-game) 评测推理流程的推箱子单步表现。 |
| [tasksource](https://github.com/sileod/tasksource) | 数据整理 | 将 Valen 游戏样本整理为类型化决策数据（[数据审计](https://github.com/sileod/tasksource/blob/main/docs/jev/audits/game-expansion-audit.md)）。 |

---

<a id="more-from-valen-team"></a>

## 来自 Valen Team 开源生态

[Valen Team · 万澜](https://github.com/Valen-Team) 致力于构建面向快速决策与自进化智能体的开源技术栈，覆盖**决策模型**、**轨迹与评测基建**以及**桌面级 AI 助手**。

<div align="center">
<table>
  <tr>
    <td width="50%" valign="top" align="center">
      <a href="https://github.com/Valen-Team/Roller/blob/main/README_zh-CN.md"><img src="https://raw.githubusercontent.com/Valen-Team/.github/main/profile/assets/project-roller.svg" width="280" alt="Roller"></a><br>
      <strong><a href="https://github.com/Valen-Team/Roller/blob/main/README_zh-CN.md">Roller →</a></strong><br>
      并行调度 8 种 Agent 运行时刷 10 大基准，自动评分并一键导出 SFT 与 Hugging Face 训练数据。
    </td>
    <td width="50%" valign="top" align="center">
      <a href="https://github.com/Valen-Team/valen-skydive/blob/main/README.zh-CN.md"><img src="https://raw.githubusercontent.com/Valen-Team/.github/main/profile/assets/project-skydive.svg" width="280" alt="Valen Skydive"></a><br>
      <strong><a href="https://github.com/Valen-Team/valen-skydive/blob/main/README.zh-CN.md">Valen Skydive →</a></strong><br>
      看看 Valen-Decision 4B 如何在我们的开源桌面助手里担任“第二大脑”，独立复核每一次点击。
    </td>
  </tr>
</table>
</div>

<p align="center">
  <a href="https://github.com/Valen-Team"><img src="https://img.shields.io/badge/Follow-%40Valen--Team-3964FE?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="在 GitHub 关注 @Valen-Team"></a>
  <br>
  <sub>在 GitHub 关注 <strong>Valen Team</strong>，第一时间获取新开源决策模型、Agent 评测基建与桌面助手发布动态。</sub>
</p>

---

<a id="contributions"></a>

## 参与贡献与交流

**[快速反馈](https://github.com/Valen-Team/Valen/issues/new?template=feedback.yml)** 欢迎分享难判的样例、意外的预测或评测结果。中英文均可，几句话就够了。

**想参与开发？** [查看可认领任务](https://github.com/Valen-Team/Valen/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22ready+for+PR%22)，或[提出改动建议](https://github.com/Valen-Team/Valen/issues/new?template=feature_request.yml)。请按[贡献指南](CONTRIBUTING.md#issue-first)认领标有 `ready for PR` 的 Issue，等维护者分配给你后再提 PR。

[报告故障](https://github.com/Valen-Team/Valen/issues/new?template=bug_report.yml) · [私下报告安全或隐私问题](SECURITY.md#简体中文) · [Discord](https://discord.gg/TcVX8ks7bw) · [微信交流群](https://valen-team.github.io/zh-Hans/community/)

<a id="贡献者"></a>
<a href="https://github.com/Valen-Team/Valen/tree/contributor-cards">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Valen-Team/Valen/contributor-cards/contributors-zh-dark.svg">
    <img src="https://raw.githubusercontent.com/Valen-Team/Valen/contributor-cards/contributors-zh-light.svg" width="1080" alt="Valen 贡献者">
  </picture>
</a>

<details>
<summary>贡献者主页</summary>

[查看最新贡献者名单](https://github.com/Valen-Team/Valen/tree/contributor-cards)

<!-- profiles:start -->

[@Liuziyu77](https://github.com/Liuziyu77) · [@yph22](https://github.com/yph22) · [@SYuan03](https://github.com/SYuan03) · [@dexhunter](https://github.com/dexhunter) · [@yuhangzang](https://github.com/yuhangzang) · [@n24q02m](https://github.com/n24q02m)

<!-- profiles:end -->

</details>

---

<a id="许可与致谢"></a>

## 许可与致谢

代码遵循 [Apache 2.0](LICENSE) 协议，基础模型与来源数据集遵循各自许可。模型基于 [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B)，决策接口受 [TypeSafe Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) 启发。

<a id="引用"></a>

## 引用

如果 Valen-Decision 对你的研究或工程有所帮助，请引用我们的技术报告（[arXiv:2612.19976](https://arxiv.org/abs/2612.19976) · [HF Daily Paper](https://huggingface.co/papers/2612.19976)）：

```bibtex
@article{valen2026decision15,
  title   = {Valen-Decision-1.5 Technical Report},
  author  = {{Valen Team}},
  journal = {arXiv preprint arXiv:2612.19976},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.19976}
}
```
