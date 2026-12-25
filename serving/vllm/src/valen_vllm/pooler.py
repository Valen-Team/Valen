"""Compute per-candidate logits on the GPU; only logits leave the worker."""

import torch
from vllm.model_executor.layers.pooler import Pooler, PoolingParamsUpdate

from valen_vllm._vllm_compat import valen_pooling_task
from valen_vllm.head import parse_valen_layout, pool_features


class ValenPooler(Pooler):
    def __init__(self, head, grounding=None):
        super().__init__()
        self.head = head
        self.grounding = grounding

    def answer(self, hidden, layout):
        """Candidate logits, or a bbox question's five values, in question order."""
        _, questions = parse_valen_layout(layout, len(hidden))
        counts = [len(q.candidates) for q in questions]
        parts = (
            list(self.head(pool_features(hidden, layout)).split(counts))
            if any(counts)
            else [None] * len(counts)
        )
        for index, q in enumerate(questions):
            if q.image is not None:
                start, rows, cols = q.image
                parts[index] = self.grounding(
                    hidden[q.decision], hidden[start : start + rows * cols], (rows, cols)
                )
        return torch.cat(parts)

    def get_supported_tasks(self):
        return {valen_pooling_task()}

    def get_pooling_updates(self, task):
        return PoolingParamsUpdate(requires_token_ids=True)

    @torch.no_grad()
    def forward(self, hidden_states, pooling_metadata):
        cursor = pooling_metadata.get_pooling_cursor()
        lengths = cursor.num_scheduled_tokens_cpu.tolist()
        outputs, offset = [], 0
        for index, (params, length, full_length, finished) in enumerate(
            zip(
                pooling_metadata.pooling_params,
                lengths,
                pooling_metadata.prompt_lens.tolist(),
                cursor.get_finished_mask(),
            )
        ):
            hidden = hidden_states[offset : offset + length]
            offset += length
            layout = (params.extra_kwargs or {}).get("valen_layout")
            if layout is None:
                # vLLM profiling and GPU V2 warmup call the pooler without metadata.
                token_ids = pooling_metadata.get_prompt_token_ids_cpu()[index]
                is_zero_profile = token_ids.numel() > 0 and torch.all(token_ids == 0)
                is_range_warmup = token_ids.numel() > 0 and torch.equal(
                    token_ids,
                    torch.arange(
                        token_ids.numel(),
                        dtype=token_ids.dtype,
                        device=token_ids.device,
                    ),
                )
                if not (is_zero_profile or is_range_warmup):
                    raise ValueError(
                        "Valen decisions require /v1/systemone and decision layout metadata"
                    )
                outputs.append(hidden_states.new_zeros(1, dtype=torch.float32))
                continue
            if length != full_length or not finished:
                raise ValueError(
                    "Valen needs a complete prefill, without prefix reuse or chunking"
                )
            outputs.append(self.answer(hidden, layout))
        return outputs
