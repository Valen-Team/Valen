"""Numerical and contract tests independent of CUDA/vLLM native extensions."""

import base64
import importlib.util
import io
import math
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
from valen_vllm.answers import answers
from valen_vllm.configuration import ValenQwenConfig
from valen_vllm.endpoint import ValenEndpointPlugin, read_image
from valen_vllm.head import (
    ValenMixerHead,
    ValenQuestion,
    pack_valen_layout,
    parse_valen_layout,
    pool_features,
)
from valen_vllm.protocol import SystemOneRequest


def request():
    return SystemOneRequest(
        model="valen",
        state="An invoice was charged twice.",
        questions={
            "route": {
                "type": "choice",
                "instructions": "Who?",
                "criteria": {"billing": "Billing", "support": "Support"},
            },
            "urgent": {"type": "noul", "instructions": "Urgent?"},
            "severity": {
                "type": "score",
                "instructions": "How severe?",
                "criteria": ["Low", "Medium", "High"],
            },
        },
    )


class TestNumerics(unittest.TestCase):
    def test_roles_match_trained_reference_with_image_shift(self):
        torch.manual_seed(27)
        h = torch.randn(36, 12, dtype=torch.bfloat16)
        questions = [
            ValenQuestion((5, 8), ((10, 13), (14, 16)), 22),
            ValenQuestion((8, 10), ((16, 18),), 24),
        ]
        layout = pack_valen_layout(30, 5, questions)
        actual = pool_features(h, layout)
        expected = []
        for q in questions:
            for a, b in q.candidates:
                expected.append(
                    torch.stack(
                        [
                            h[:11].float().mean(0),
                            h[q.instruction[0] + 6 : q.instruction[1] + 6]
                            .float()
                            .mean(0),
                            h[a + 6 : b + 6].float().mean(0),
                            h[q.decision + 6].float(),
                        ]
                    )
                )
        torch.testing.assert_close(actual, torch.stack(expected), rtol=0, atol=0)
        self.assertEqual(actual.dtype, torch.float32)

    def test_mixer_matches_training_head(self):
        root = Path(__file__).resolve().parents[3]
        ref = root / "valen/modeling/qwen/heads.py"
        if not ref.is_file():
            model = os.environ.get("VALEN_TEST_MODEL")
            ref = Path(model or ".") / "heads.py"
        if not ref.is_file():
            self.skipTest("training/reference head source not available")
        spec = importlib.util.spec_from_file_location("training_heads", ref)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        torch.manual_seed(9)
        trained = module.MixerHead(
            12, width=8, layers=2, token_hidden=5, channel_hidden=16
        ).float()
        native = ValenMixerHead(
            12,
            {
                "head_width": 8,
                "head_layers": 2,
                "head_token_hidden_dim": 5,
                "head_channel_hidden_dim": 16,
            },
        )
        native.load_state_dict(trained.state_dict(), strict=True)
        features = torch.randn(11, 4, 12, dtype=torch.bfloat16)
        torch.testing.assert_close(
            native(features), trained.score_features(features), rtol=0, atol=0
        )
        self.assertTrue(all(p.dtype == torch.float32 for p in native.parameters()))

    def test_head_stays_fp32_under_backbone_default_dtype(self):
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            head = ValenMixerHead(4, {})
        finally:
            torch.set_default_dtype(previous)
        self.assertTrue(all(p.dtype == torch.float32 for p in head.parameters()))

    def test_layout_rejects_bad_or_partial_spans(self):
        good = pack_valen_layout(12, 3, [ValenQuestion((3, 5), ((5, 8),), 10)])
        for bad, length in [
            (good, 11),
            (good + [0], 12),
            ([12, 3, 1], 12),
            ([12, 0, 1, 3, 5, 10, 1, 5, 8], 12),
            ([12, 3, 1, 3, 5, 10, 1, 8, 7], 12),
            ([12, 3, True], 12),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_valen_layout(bad, length)

    def test_answer_semantics(self):
        got = answers(request(), [0, 0, 1000, -1000, 0, 0, 0])
        self.assertEqual(got["route"]["choice"], "billing")
        self.assertEqual(got["route"]["confidence"], 0)
        self.assertEqual(got["urgent"]["noul"], 1)
        self.assertAlmostEqual(got["severity"]["score"], 1)
        self.assertEqual(list(got["severity"]["probabilities"]), ["0", "1", "2"])
        for logits in ([0], [math.nan] * 7, [math.inf] * 7):
            with self.assertRaises(RuntimeError):
                answers(request(), logits)


class TestContract(unittest.TestCase):
    def test_invalid_questions_fail(self):
        for q in [
            {"type": "choice", "instructions": "x", "criteria": {}},
            {"type": "score", "instructions": "x", "criteria": ["Only"]},
            {"type": "noul", "instructions": "x", "criteria": ["wrong"]},
        ]:
            with self.subTest(q=q), self.assertRaises(ValidationError):
                SystemOneRequest(model="valen", state="x", questions={"q": q})

    def test_model_and_questions_required(self):
        for bad in [
            {"state": "x", "questions": {}},
            {"model": "valen", "state": "x", "questions": {}},
        ]:
            with self.assertRaises(ValidationError):
                SystemOneRequest(**bad)

    def test_reserved_hosted_fields_rejected(self):
        with self.assertRaises(ValidationError):
            SystemOneRequest(**request().model_dump(), input="x")

    def test_native_config_preserves_architecture_and_precision(self):
        c = ValenQwenConfig(
            architectures=["ValenQwenForDecisionMaking"],
            valen_backbone_autocast_dtype="bfloat16",
        )
        self.assertEqual(c.architectures, ["ValenQwenForDecisionMaking"])
        self.assertEqual(c.dtype, torch.bfloat16)
        self.assertEqual(c.text_config.dtype, torch.bfloat16)

    def test_endpoint_schema_and_not_ready(self):
        app = FastAPI()
        ValenEndpointPlugin().attach_router(app)
        client = TestClient(app)
        response = client.post("/v1/systemone", json=request().model_dump())
        self.assertEqual(response.status_code, 503)
        response = client.post("/v1/systemone", json={"model": "valen"})
        self.assertEqual(response.status_code, 422)

    def test_image_decoding_and_no_server_path_fetching(self):
        buf = io.BytesIO()
        Image.new("RGB", (12, 8), "red").save(buf, format="PNG")
        source = SimpleNamespace(
            url="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        )
        self.assertEqual(read_image(source).size, (12, 8))
        for url in [
            "/etc/passwd",
            "file:///etc/passwd",
            "https://example.org/image.png",
            "data:image/png;base64,%%%",
        ]:
            with self.assertRaises(ValueError):
                read_image(SimpleNamespace(url=url))


class TestVllmCompatibility(unittest.TestCase):
    def test_valen_pooling_task_matches_runtime(self):
        from valen_vllm._vllm_compat import valen_pooling_task

        runner = "VLLM_USE_V2_MODEL_RUNNER"
        tasks = {"classify", "embed", "token_embed", "token_classify", "embed&token_classify"}
        with_plugin = tasks | {"plugin"}
        for legacy, setting, cpu, gpu_tasks, cpu_tasks, expected in [
            (True, "0", False, tasks, None, "plugin"),
            (True, "1", False, tasks, None, "classify"),
            (False, None, False, tasks, with_plugin, "classify"),
            (False, None, True, with_plugin, tasks, "classify"),
            (False, None, False, with_plugin, tasks, "plugin"),
            (False, None, True, tasks, with_plugin, "plugin"),
        ]:
            envs = SimpleNamespace(environment_variables={runner: int} if legacy else {})
            platform = SimpleNamespace(uses_standalone_cpu_model_runner=lambda: cpu)
            modules = {
                "vllm": SimpleNamespace(envs=envs),
                "vllm.platforms": SimpleNamespace(current_platform=platform),
                "vllm.v1.worker.gpu.pool.pooling_runner": SimpleNamespace(
                    _SUPPORTED_TASKS=gpu_tasks
                ),
                "vllm.v1.worker.cpu.pooling_runner": SimpleNamespace(
                    _SUPPORTED_TASKS=cpu_tasks
                ),
            }
            with self.subTest(legacy=legacy, setting=setting, cpu=cpu, expected=expected):
                with patch.dict(sys.modules, modules), patch.dict(
                    os.environ, {runner: setting} if setting else {}, clear=True
                ):
                    self.assertEqual(valen_pooling_task(), expected)
                    self.assertIn(expected, ValenEndpointPlugin.required_tasks)

    def test_launch_server_runner_env(self):
        from valen_vllm import launch_server

        runner = "VLLM_USE_V2_MODEL_RUNNER"
        for legacy, initial, expected in [
            (True, None, "0"),
            (True, "1", "1"),
            (False, "0", None),
            (False, "1", "1"),
            (False, None, None),
        ]:
            envs = SimpleNamespace(environment_variables={runner: int} if legacy else {})
            with (
                self.subTest(legacy=legacy, initial=initial),
                patch.dict(sys.modules, {"vllm": SimpleNamespace(envs=envs)}),
                patch.dict(os.environ, {runner: initial} if initial else {}, clear=True),
                patch("valen_vllm.register"),
                patch("os.execvp") as execute,
                patch.object(sys, "argv", ["launch_server"]),
            ):
                launch_server.main()
                execute.assert_called_once()
                self.assertEqual(os.environ.get(runner), expected)

    def _load_pooler_cls(self):
        try:
            from valen_vllm.pooler import ValenPooler

            return ValenPooler
        except ModuleNotFoundError:
            pooler_mod = SimpleNamespace(
                Pooler=torch.nn.Module,
                PoolingParamsUpdate=lambda **kwargs: SimpleNamespace(**kwargs),
            )
            stubs = {
                "vllm": SimpleNamespace(),
                "vllm.model_executor": SimpleNamespace(),
                "vllm.model_executor.layers": SimpleNamespace(pooler=pooler_mod),
                "vllm.model_executor.layers.pooler": pooler_mod,
            }
            with patch.dict(sys.modules, stubs):
                sys.modules.pop("valen_vllm.pooler", None)
                try:
                    from valen_vllm.pooler import ValenPooler

                    return ValenPooler
                finally:
                    sys.modules.pop("valen_vllm.pooler", None)

    def test_pooler_allows_profiler_and_warmup_without_layout(self):
        pooler = self._load_pooler_cls()(head=None)

        def metadata_for(token_ids):
            n = max(int(token_ids.numel()), 1)
            cursor = SimpleNamespace(
                num_scheduled_tokens_cpu=torch.tensor([n]),
                get_finished_mask=lambda: [True],
            )
            return SimpleNamespace(
                pooling_params=[SimpleNamespace(extra_kwargs=None)],
                prompt_lens=torch.tensor([n]),
                get_pooling_cursor=lambda: cursor,
                get_prompt_token_ids_cpu=lambda: [token_ids],
            )

        for label, token_ids in [
            ("all_zeros", torch.zeros(8, dtype=torch.long)),
            ("single_zero", torch.zeros(1, dtype=torch.long)),
            ("arange_int64", torch.arange(8, dtype=torch.long)),
            ("arange_int32", torch.arange(4, dtype=torch.int32)),
        ]:
            with self.subTest(valid=label):
                hidden = torch.randn(token_ids.numel(), 4, dtype=torch.bfloat16)
                got = pooler(hidden, metadata_for(token_ids))
                self.assertEqual(len(got), 1)
                self.assertEqual(got[0].dtype, torch.float32)
                torch.testing.assert_close(
                    got[0], torch.zeros(1, dtype=torch.float32), rtol=0, atol=0
                )

        for label, token_ids in [
            ("empty", torch.tensor([], dtype=torch.long)),
            ("arbitrary_nonzero", torch.tensor([1, 5, 9], dtype=torch.long)),
            ("range_starting_at_one", torch.tensor([1, 2, 3], dtype=torch.long)),
            ("permuted_range", torch.tensor([0, 2, 1], dtype=torch.long)),
        ]:
            with (
                self.subTest(invalid=label),
                self.assertRaisesRegex(ValueError, "decision layout metadata"),
            ):
                hidden = torch.randn(max(token_ids.numel(), 1), 4, dtype=torch.bfloat16)
                pooler(hidden, metadata_for(token_ids))
