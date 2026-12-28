"""Keep vLLM's backend resolution and honor explicit CLI choices."""

from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from threading import Lock

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models import register_model_config
from vllm.model_executor.models.config import MODELS_CONFIG_MAP, VerifyAndUpdateConfig

from vllm_rlt.plugin import LOOP_MODELS

logger = init_logger(__name__)
_implicit_backend = ContextVar("rlt_implicit_backend", default=False)
_hook_lock = Lock()
_hook_users: Counter[str] = Counter()


def _release_hook(architecture: str) -> None:
    # Overlapping CLI launches can finish in either order. Never unregister
    # a hook another plugin installed while the server was running.
    with _hook_lock:
        _hook_users[architecture] -= 1
        if not _hook_users[architecture]:
            del _hook_users[architecture]
            if MODELS_CONFIG_MAP.get(architecture) is _LoopExecutorConfig:
                del MODELS_CONFIG_MAP[architecture]


def _acquire_hooks(scope: ExitStack) -> None:
    with _hook_lock:
        for architecture in LOOP_MODELS:
            existing = MODELS_CONFIG_MAP.get(architecture)
            if existing is None:
                register_model_config(architecture, _LoopExecutorConfig)
            elif existing is not _LoopExecutorConfig:
                logger.debug_once(
                    "Skipping automatic MP selection for %s with an existing config hook.",
                    architecture,
                )
                continue
            elif architecture not in _hook_users:
                # Already registered outside this scope.
                continue
            _hook_users[architecture] += 1
            scope.callback(_release_hook, architecture)


@contextmanager
def executor_selection(backend: object) -> Iterator[None]:
    # ParallelConfig resolves None before the model hook runs. Keep the
    # original intent local to this CLI invocation, including nested launches.
    implicit = backend is None
    with ExitStack() as scope:
        if implicit:
            _acquire_hooks(scope)
        token = _implicit_backend.set(implicit)
        scope.callback(_implicit_backend.reset, token)
        yield


class _LoopExecutorConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        parallel = vllm_config.parallel_config
        if not _implicit_backend.get() or parallel.distributed_executor_backend != "mp":
            return
        # vLLM enables iteration timing only for its built-in backend names.
        if vllm_config.gpu_iteration_timing:
            return

        from vllm_rlt.worker.multiproc_executor import can_combine_loop_steps

        if can_combine_loop_steps(vllm_config):
            parallel.distributed_executor_backend = (
                "vllm_rlt.worker.multiproc_executor.LoopMultiprocExecutor"
            )
            logger.info("Using LoopMultiprocExecutor for async TP (native output rank)")
