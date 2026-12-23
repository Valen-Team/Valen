"""Runtime compatibility helpers for serving Valen across vLLM versions."""

import os


def supports_v1_model_runner() -> bool:
    """Return True when the installed vLLM still defines VLLM_USE_V2_MODEL_RUNNER."""
    try:
        from vllm import envs
    except ImportError:
        return False
    return "VLLM_USE_V2_MODEL_RUNNER" in getattr(envs, "environment_variables", ())


def _pooling_runner_supported_tasks():
    try:
        from vllm.platforms import current_platform

        uses_standalone = (
            getattr(current_platform, "uses_standalone_cpu_model_runner", None)
        )
        if callable(uses_standalone) and uses_standalone():
            from vllm.v1.worker.cpu.pooling_runner import _SUPPORTED_TASKS

            return _SUPPORTED_TASKS
    except ImportError:
        pass
    try:
        from vllm.v1.worker.gpu.pool.pooling_runner import _SUPPORTED_TASKS

        return _SUPPORTED_TASKS
    except ImportError:
        return None


def valen_pooling_task() -> str:
    """Return the pooling task accepted by the installed vLLM runtime."""
    if supports_v1_model_runner() and os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == "0":
        return "plugin"
    supported = _pooling_runner_supported_tasks()
    if supported is not None and "plugin" not in supported:
        return "classify"
    return "plugin"
