from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor


@pytest.mark.parametrize(
    "enable_bmm,enable_jit", [(False, False), (False, True), (True, False), (True, True)]
)
def test_post_load_registration(monkeypatch, enable_bmm, enable_jit):
    import sys

    from vllm.v1.worker.gpu import buffer_utils
    from vllm.v1.worker.gpu import model_runner as native

    from tests.plugin.test_uva_capacity import INKLING, _config, _patch_cpu_runner
    from vllm_rlt.worker import model_runner
    from vllm_rlt.worker.model_runner import LoopModelRunner

    _patch_cpu_runner(monkeypatch, buffer_utils, native)
    config = _config(INKLING, 2, optional_pools=False)
    config.additional_config = {"rlt_inkling_batch_invariant_bmm": enable_bmm}
    config.kernel_config.enable_jit_warmup = enable_jit
    # SM86/SM90 and model structure are covered by test_inkling_controller.
    monkeypatch.setattr("vllm_rlt.config.validate_controller_config", Mock())
    runner = LoopModelRunner(config, torch.device("cpu"), graph_mode=None)
    runner._loop_cudagraph_manager = SimpleNamespace(sizes=frozenset({1, 8}))
    runner.max_num_tokens = 64
    bound = object()

    def native_load(self):
        self.model = SimpleNamespace(model=bound)

    def register(model, max_tokens, sizes, device):
        assert model is bound
        assert (max_tokens, sizes, device) == (64, {1, 8}, runner.device)
        assert JitWarmupRegistry._active.get() is runner.jit_warmup_registry

    call = Mock(side_effect=register)
    module = "vllm_rlt.ops.batch_invariant_bmm_warmup"
    monkeypatch.setitem(
        sys.modules,
        module,
        SimpleNamespace(register_controller_warmup=call) if runner._warm_controller_bmm else None,
    )
    monkeypatch.setattr(model_runner.GPUModelRunner, "load_model", native_load)
    runner.load_model()
    assert call.call_count == int(enable_bmm and enable_jit)


@pytest.mark.parametrize(
    "max_tokens,buckets,upper", [(33, (), 33), (31, (16, 32), 32), (80, (1, 8), 80)]
)
def test_registration_uses_loaded_views_and_physical_bounds(max_tokens, buckets, upper):
    from vllm_rlt.ops.batch_invariant_bmm_warmup import _warmup_owner, register_controller_warmup

    # A non-standard leading stride and an unaligned BF16 slice must survive.
    raw = torch.empty(4, 16, 33, dtype=torch.bfloat16)
    down = raw[:, :, 1:]
    model = SimpleNamespace(loop_core=range(2), layers=[SimpleNamespace(controller_down=down)] * 2)
    registry = JitWarmupRegistry(None)
    with registry.activate():
        for _ in range(2):
            register_controller_warmup(model, max_tokens, buckets, down.device)
    calls = registry._registrations[_warmup_owner]
    assert len(registry) == len(calls) == 2
    for (_, kw), view in zip(calls, (down[:3].transpose(1, 2), down[3:].transpose(1, 2))):
        assert kw["max_rows"] == upper
        assert kw["weight"] == TritonWarmupTensor(
            view.dtype, shape=tuple(view.shape), strides=view.stride(), aligned=False
        )


@pytest.mark.parametrize("sms", [68, 132])
@pytest.mark.parametrize("streams", [1, 3])
def test_candidates_match_native_launch(monkeypatch, streams, sms):
    from vllm_rlt.ops import batch_invariant_bmm as ops
    from vllm_rlt.ops.batch_invariant_bmm_warmup import _warmup_inputs

    monkeypatch.setattr(ops, "_BLOCK_SIZES_RESOLVED", True)
    monkeypatch.setattr(ops, "_NUM_SMS", sms)
    monkeypatch.setattr(ops.current_platform, "is_cuda", lambda: True)
    weight = torch.empty(streams, 64, 4608, dtype=torch.bfloat16, device="meta").transpose(1, 2)
    ptr = TritonWarmupTensor(weight.dtype, shape=tuple(weight.shape), strides=weight.stride())
    rows = list(_warmup_inputs(weight=ptr, max_rows=512, device=weight.device))
    assert [x["M"] for x in rows] == list(range(1, 513))
    assert any(x["BLOCK_SIZE_M"] == 64 and x["BLOCK_SIZE_N"] == 32 and x["M"] % 16 for x in rows)
    original = ops.bmm_kernel
    capture = Mock()

    class Launcher:
        def __getitem__(self, grid):
            return lambda *args, **cfg: capture(grid, args, cfg)

    monkeypatch.setattr(ops, "bmm_kernel", Launcher())
    for m in (1, 8, 16, 17, 32, 33, 48, 63, 64, 65, 256, 511, 512):
        a = torch.empty(streams, m, 4608, dtype=weight.dtype, device=weight.device)
        c = ops.bmm_batch_invariant(a, weight)
        grid, args, cfg = capture.call_args.args
        row = dict(rows[m - 1])
        assert row.pop("grid") == grid
        for key in original.arg_names[:3]:
            row.pop(key)
        assert args[0] is a and args[1] is weight and args[2] is c
        assert row == (dict(zip(original.arg_names[3:], args[3:])) | cfg)
