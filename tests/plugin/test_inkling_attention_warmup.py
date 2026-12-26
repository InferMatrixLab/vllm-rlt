"""Check geometry-dependent Inkling warmup registrations without creating a CUDA context."""

from types import SimpleNamespace as NS
from typing import cast

import pytest
import torch


def _graphs(*sizes, decode=()):
    return NS(
        sizes=frozenset((*sizes, *decode)),
        prefill_sizes=sizes,
        decode_sizes=decode,
    )


@pytest.fixture
def runner(monkeypatch):
    from vllm.config import VllmConfig
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
    from vllm.models.inkling2.nvidia import ops
    from vllm.models.inkling2.nvidia.ops import attention
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.models.inkling2 import prefill_warmup
    from vllm_rlt.models.inkling2.model_state import LoopInklingModelState
    from vllm_rlt.worker.model_runner import LoopModelRunner

    platform = attention.current_platform
    device_info = NS(sm=90, units=132, smem=228 * 1024)
    monkeypatch.setattr(attention, "num_compute_units", lambda: device_info.units)
    monkeypatch.setattr(platform, "is_cuda", lambda: True)
    monkeypatch.setattr(platform, "is_arch_support_pdl", lambda: device_info.sm >= 90)
    monkeypatch.setattr(
        platform, "is_device_capability_family", lambda f: device_info.sm // 10 == f // 10
    )
    # Avoid sharing the native backend selector's process cache between targets.
    monkeypatch.setattr(ops, "use_sm100_kernels", ops.use_sm100_kernels.__wrapped__)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: divmod(device_info.sm, 10))
    monkeypatch.setattr(prefill_warmup, "get_max_shared_memory_bytes", lambda: device_info.smem)
    text = NS(
        model_type="inkling2_model",
        num_loop_passes=3,
        loop_share_cache=False,
        n_routed_experts=128,
        num_experts_per_tok=8,
        loop_config={"is_varloop": True},
    )
    config = NS(
        device_info=device_info,
        parallel_config=NS(
            tensor_parallel_size=2,
            world_size=2,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            use_ubatching=False,
            enable_expert_parallel=False,
        ),
        model_config=NS(hf_text_config=text, dtype=torch.bfloat16),
        scheduler_config=NS(async_scheduling=False),
        cache_config=NS(enable_prefix_caching=False),
        kernel_config=NS(enable_jit_warmup=True),
        max_concurrent_batches=2,
        additional_config={},
        kv_transfer_config=None,
        speculative_config=None,
        lora_config=None,
    )

    def init(self, config, device):
        self.vllm_config = config
        self.device = device
        self.model_config = NS(
            get_hidden_size=lambda: 2304,
            hf_text_config=config.model_config.hf_text_config,
            max_model_len=8192,
        )
        self.parallel_config = config.parallel_config
        state = LoopInklingModelState.__new__(LoopInklingModelState)
        state.model_config, state.vllm_config = config.model_config, config
        state.device, state.dtype = device, config.model_config.dtype
        self.model_state = state
        self.jit_warmup_registry = JitWarmupRegistry(config)
        self.max_num_reqs, self.max_num_tokens = 128, 512
        tp = self.parallel_config.tensor_parallel_size
        h, kv, d = 24 // tp, 8 // tp, 128
        q = [h * d, h * 64, h * d, h]
        fused = [*q, kv * d, kv * d]
        if sum(fused) % 8:
            fused.append(-sum(fused) % 8)

        def owner(name):
            return NS(
                prefix=name,
                kv_cache=torch.empty(3, kv, 64, 2 * d, device="meta", dtype=torch.bfloat16),
            )

        layers = []
        for i in range(4):
            # Prelude/Coda own one cache. Each Core layer has per-pass owners.
            passes = text.num_loop_passes if 0 < i < 3 else 1
            attn = NS(
                **vars(owner(str(i))),
                pass_caches=[owner(f"{i}.{j}") for j in range(1, passes)],
                conv_states=[None] * passes,
                fp8_kv=False,
                is_local=i % 2 == 0,
                num_heads=h,
                num_kv_heads=kv,
                head_dim=d,
                rel_extent=1024,
                split_sizes=fused.copy(),
                q_side_splits=[*q, -sum(q) % 8],
            )
            layers.append(NS(attn=attn))
        self.model = NS(model=NS(layers=layers, loop_core=range(1, 3)))

    def bind(self):
        owners = [
            owner
            for layer in self.model.model.layers
            for owner in (layer.attn, *layer.attn.pass_caches)
        ]
        self.block_tables = NS(
            input_block_tables=[
                torch.empty(128, 72, dtype=torch.int32, device="meta") for _ in owners
            ]
        )
        self.kv_cache_config = NS(
            kv_cache_groups=[NS(kv_cache_specs={o.prefix: None}) for o in owners]
        )

    # TP1 creates UVA staging pools before binding KV. They are not used
    # by the compile-only registry.
    monkeypatch.setattr("vllm_rlt.worker.model_runner.UvaBufferPool", lambda *a, **kw: None)
    monkeypatch.setattr(GPUModelRunner, "__init__", init)
    monkeypatch.setattr(GPUModelRunner, "initialize_kv_cache", bind)
    return config, lambda: LoopModelRunner(cast(VllmConfig, config), torch.device("cuda"), None)


def _cases(runner, provider, generate):
    return [
        c for _, kw in runner.jit_warmup_registry._registrations[provider] for c in generate(**kw)
    ]


def test_model_owns_warmup_eligibility_with_self_speculation(runner):
    config, build = runner
    config.additional_config["rlt_self_speculation"] = True
    r = build()
    calls = []
    r.model_state = NS(register_loop_warmup=calls.append)
    r.initialize_kv_cache()
    assert calls == [r]


@pytest.mark.parametrize("sm,expected_splits,warmup", [(90, 32, True), (100, 1, False)])
def test_triton_warmup_and_sm100_decode_plan_are_mutually_exclusive(
    runner, monkeypatch, sm, expected_splits, warmup
):
    from vllm.models.inkling2.nvidia import ops

    from vllm_rlt.core.loop_types import LoopOp
    from vllm_rlt.models.inkling2 import metadata, model
    from vllm_rlt.worker.loop_execution import LoopExecution, loop_execution

    config, build = runner
    config.device_info.sm = sm
    # The fixture uncaches the native selector. Use it in both import sites.
    monkeypatch.setattr(model, "use_sm100_kernels", ops.use_sm100_kernels)
    monkeypatch.setattr(metadata, "num_compute_units", lambda: config.device_info.units)
    r = build()
    r.initialize_kv_cache()
    assert bool(len(r.jit_warmup_registry)) is warmup
    layers = r.model.model.layers
    for layer in layers:
        layer.attn._plan_decode = lambda md, tokens: (tokens, tokens, 32)
    r.model._forward_step = lambda *args: None
    step = LoopExecution(LoopOp.CORE, (), {}, {}, NS(warming_up=True))
    token = loop_execution.set(step)
    try:
        model.LoopInklingForConditionalGeneration.forward(r.model, None, torch.arange(128))
        nonlocal_attn = next(layer.attn for layer in layers if not layer.attn.is_local)
        assert nonlocal_attn._plan_decode(NS(max_query_len=1), 128)[2] == expected_splits
    finally:
        loop_execution.reset(token)


def test_attention_and_combine_classes(runner):
    from vllm_rlt.models.inkling2 import attention_warmup as w

    _, build = runner
    r = build()
    assert not len(r.jit_warmup_registry)
    r.initialize_kv_cache()
    r.initialize_kv_cache()
    assert len(r.jit_warmup_registry) == 5
    attn = _cases(r, w._attention, w._attention_cases)
    assert len(attn) == 15
    assert {(c["WINDOW"], c["BLOCK_M"], c["BLOCK_N"]) for c in attn} == {
        (0, 16, 128),
        (1024, 16, 128),
        (0, 32, 128),
        (0, 64, 64),
        (1024, 32, 128),
        (1024, 64, 64),
    }
    assert {
        (c["WINDOW"], c["BLOCK_M"], c["num_splits"]) for c in attn if c["MODE"] == w.MODE_PARTIAL
    } == {(w, m, s) for m in (16, 32, 64) for w, s in ((0, 33), (0, 16), (1024, 9))}
    for c in attn:
        gated = c["num_splits"] == 1
        assert c["MODE"] == (w.MODE_GATED if gated else w.MODE_PARTIAL)
        assert c["Out"].dtype == c["Lse"].dtype == (torch.bfloat16 if gated else torch.float32)
        assert c["stride_out_t"] == (1536 if gated else 0)
        assert c["grid"][1] == 4 * c["num_splits"]
        assert (c["stride_kv_blk"], c["stride_kv_slot"], c["stride_kv_h"]) == (65536, 256, 16384)
        assert c["stride_bt"] == 72
    merges = _cases(r, w._combine, w._combine_cases)
    # With no graphs, only exact prefixes require merge representatives.
    assert all(c["num_actual_tokens"] == c["num_tokens"] for c in merges)
    assert {(c["NUM_SPLITS"], c["BLOCK_D"], c["num_actual_tokens"]) for c in merges} >= {
        (15, 32, 13),
        (14, 32, 14),
        (13, 32, 15),
        (11, 32, 17),
        (7, 32, 25),
        (6, 32, 29),
        (4, 32, 40),
        (4, 128, 43),
        (4, 128, 48),
    }

    def alignment(n):
        return (n == 1, n % 16 == 0)

    assert len(
        {
            (
                c["NUM_SPLITS"],
                c["BLOCK_D"],
                alignment(c["num_tokens"]),
                alignment(c["num_actual_tokens"]),
            )
            for c in merges
        }
    ) == len(merges)
    for c in merges:
        assert c["BLOCK_S"] == 1 << (c["NUM_SPLITS"] - 1).bit_length()
        assert c["launch_pdl"] and c["GATED"]
        assert c["num_tokens"] >= c["num_actual_tokens"]
        assert c["BLOCK_D"] == (128 if c["num_tokens"] * 12 >= 512 else 32)


def test_mixed_tails_follow_piecewise_buckets(runner):
    from vllm_rlt.models.inkling2 import attention_warmup as w

    _, build = runner
    r = build()
    r._loop_cudagraph_manager = _graphs(16, 32, 64, 512)
    r.initialize_kv_cache()
    merges = _cases(r, w._combine, w._combine_cases)
    attention = _cases(r, w._attention, w._attention_cases)
    assert len(attention) == 13
    assert any(c["WINDOW"] == 0 and c["BLOCK_M"] == 32 and c["num_splits"] == 16 for c in attention)
    # Merge keys depend on live/physical alignment and tile, not the exact
    # representative. Retain the previously observed mixed-tail classes.
    assert {
        (c["NUM_SPLITS"], c["num_actual_tokens"] % 16 == 0, c["BLOCK_D"])
        for c in merges
        if c["num_tokens"] % 16 == 0
    } >= {
        (15, False, 32),
        (14, False, 32),
        (3, True, 32),
        (5, True, 32),
        (7, False, 32),
        (8, True, 32),
        (6, False, 128),
        (7, False, 128),
        (8, False, 128),
        (12, True, 128),
        (13, True, 32),
    }
    r = build()
    r._loop_cudagraph_manager = _graphs(20, 28, 56, 512)
    r.initialize_kv_cache()
    for case in _cases(r, w._combine, w._combine_cases):
        if case["num_actual_tokens"] != case["num_tokens"]:
            assert case["num_tokens"] in (20, 28, 56, 512)


def test_mixed_tails_respect_serving_limits(runner):
    from vllm_rlt.models.inkling2 import attention_warmup as w

    _, build = runner
    r = build()
    r._loop_cudagraph_manager = _graphs(16, 32, 64)
    r.max_num_reqs, r.max_num_tokens = 14, 16
    r.initialize_kv_cache()
    merges = _cases(r, w._combine, w._combine_cases)
    tails = {(c["NUM_SPLITS"], c["num_actual_tokens"]) for c in merges}
    assert {(15, 14), (14, 15), (3, 16), (5, 16)} <= tails
    assert all(c["num_tokens"] <= 16 for c in merges)
    # Do not warm the 16-aligned split class when the request cap is one.
    assert not any(
        c["num_splits"] == 16
        for _, kw in r.jit_warmup_registry._registrations[w._attention]
        for c in w._attention_cases(**{**kw, "max_reqs": 1})
    )


def test_staging_and_metadata_cases(runner):
    from vllm_rlt.models.inkling2 import attention_warmup as w

    _, build = runner
    r = build()
    r._loop_cudagraph_manager = _graphs(16, 512)
    r.initialize_kv_cache()
    r.initialize_kv_cache()
    assert len(r.jit_warmup_registry) == 6
    metadata = _cases(r, w._metadata, w._metadata_cases)
    assert len(metadata) == 9
    assert {(c["num_reqs"], c["num_actual_tokens"], c["num_padded_tokens"]) for c in metadata} >= {
        (1, 1, 16),
        (2, 2, 16),
        (2, 16, 16),
    }
    for c in metadata:
        assert c["n_iters"] == (c["num_reqs"] - 1).bit_length()
        assert c["num_reqs"] <= c["num_actual_tokens"] <= c["num_padded_tokens"]
        assert (
            c["qsl_ptr"].dtype
            == c["seq_idx_ptr"].dtype
            == c["query_start_ptr"].dtype
            == torch.int32
        )
    [gate] = _cases(r, w._gate, w._gate_cases)
    assert gate["stride_lse_t"] == 1 and gate["stride_lse_h"] % 16
    assert gate["X"].dtype == gate["LSE"].dtype == torch.float32
    assert gate["launch_pdl"] and not gate["enable_fp_fusion"]
    [copy] = _cases(r, w._copy, w._copy_cases)
    assert copy["tile"] == 1024 and copy["a"] == copy["b"] == 2304 and copy["c"] == 0
    assert copy["DstA"].dtype == copy["SrcC"].dtype == torch.float32
    assert copy["DstB"].dtype == torch.bfloat16


@pytest.mark.parametrize(
    ("captured", "capacity", "widths"),
    [(128, 512, [129, 257]), (128, 256, [129]), (256, 512, [257]), (512, 512, []), (255, 256, [])],
)
def test_unaligned_eager_prefill_only_above_graph_limit(
    runner, monkeypatch, captured, capacity, widths
):
    from vllm import envs

    from vllm_rlt.models.inkling2 import prefill_warmup as w

    monkeypatch.setattr(envs, "VLLM_MOE_SKIP_PADDING", True)
    _, build = runner
    r = build()
    r._loop_cudagraph_manager = _graphs(captured)
    r.max_num_tokens = capacity
    r.initialize_kv_cache()
    r.initialize_kv_cache()
    cases = r.jit_warmup_registry._registrations
    for provider in (w._router, w._select, w._combine, w._residual):
        expected = [n for n in widths if provider is not w._residual or n > 256]
        assert [kw["rows"] for _, kw in cases.get(provider, ())] == expected
    if widths:
        router = _cases(r, w._router, w._router_cases)
        assert [x["BN"] for x in router] == [128 if n > 256 else 64 for n in widths]
        assert [x["LAUNCH_DEPENDENTS"] for x in _cases(r, w._combine, w._combine_cases)] == [
            n <= 256 for n in widths
        ]


def test_attn_res_launch_option_order_matches_native(runner, monkeypatch):
    from vllm.models.inkling2.nvidia.ops import attn_res

    from vllm_rlt.models.inkling2 import prefill_warmup as w

    # The disk key alone does not detect process-local cache misses
    # from reordered launch options in Triton 3.8.
    native = {}

    class Probe:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                native.update(kwargs)

            return launch

    monkeypatch.setattr(attn_res, "_attn_res_kernel", Probe())
    rows = 257
    stack = torch.empty(1, rows, 2304, dtype=torch.bfloat16, device="meta")
    query = torch.empty(1, 2304, dtype=torch.float32, device="meta")
    attn_res.attn_res(stack, stack[0], None, query, None, 0.0, True)
    [case] = w._residual_cases(rows=rows, hidden=2304)
    assert native and list(native.items()) == [(k, v) for k, v in case.items() if k in native]


def test_skip_padding_mask_disabled(runner, monkeypatch):
    from vllm import envs

    from vllm_rlt.models.inkling2 import prefill_warmup as w

    monkeypatch.setattr(envs, "VLLM_MOE_SKIP_PADDING", False)
    _, build = runner
    r = build()
    r._loop_cudagraph_manager = _graphs(128)
    r.initialize_kv_cache()
    registered = r.jit_warmup_registry._registrations
    assert w._residual in registered
    assert not any(p in registered for p in (w._router, w._select, w._combine))


def test_no_moe_signatures_for_invalid_topk(runner):
    from vllm_rlt.models.inkling2 import prefill_warmup as w

    config, build = runner
    config.model_config.hf_text_config.num_experts_per_tok = 7
    r = build()
    r._loop_cudagraph_manager = _graphs(128)
    r.initialize_kv_cache()
    assert w._router not in r.jit_warmup_registry._registrations


def test_skip_out_of_budget(runner):
    from vllm_rlt.models.inkling2 import attention_warmup as w

    _, build = runner
    r = build()
    r.max_num_reqs, r.max_num_tokens = 17, 22
    r.initialize_kv_cache()
    assert w._copy not in r.jit_warmup_registry._registrations
    attn = _cases(r, w._attention, w._attention_cases)
    assert attn and all(c["num_tokens"] <= 22 for c in attn)
    assert {(c["WINDOW"], c["num_tokens"]) for c in attn if c["MODE"] == w.MODE_GATED} == {
        (1024, 18),
        (1024, 22),
    }
    merges = _cases(r, w._combine, w._combine_cases)
    assert merges and all(c["num_tokens"] <= 22 for c in merges)
    [gate] = _cases(r, w._gate, w._gate_cases)
    assert gate["grid"][0] == 22
    assert all(c["num_padded_tokens"] <= 22 for c in _cases(r, w._metadata, w._metadata_cases))
    r = build()
    r.max_num_reqs, r.max_num_tokens = 1, 1
    r.initialize_kv_cache()
    for provider, generate in (
        (w._attention, w._attention_cases),
        (w._combine, w._combine_cases),
        (w._metadata, w._metadata_cases),
        (w._gate, w._gate_cases),
    ):
        assert not _cases(r, provider, generate)


@pytest.mark.parametrize(
    "mode",
    [
        "disabled",
        "self_spec",
        "pd",
        "pp",
        "sm75",
        "sm100",
        "fp8",
        "stride",
        "shared",
        "pass",
        "spec",
        "ep",
        "dp",
        "lora",
        "dcp",
        "pcp",
        "ubatch",
        "dtype",
        "cache",
        "missing_core",
        "broadcast",
        "cpu",
    ],
)
def test_skip_incompatible_configuration(runner, monkeypatch, mode):
    config, build = runner
    if mode == "disabled":
        config.kernel_config.enable_jit_warmup = False
    elif mode == "self_spec":
        config.additional_config["rlt_self_speculation"] = True
    elif mode == "pd":
        config.kv_transfer_config = object()
    elif mode == "pp":
        config.parallel_config.world_size = 4
    elif mode in ("sm75", "sm100"):
        config.device_info.sm = int(mode[2:])
    elif mode == "shared":
        config.model_config.hf_text_config.loop_share_cache = True
    elif mode == "spec":
        config.speculative_config = object()
    elif mode == "ep":
        config.parallel_config.enable_expert_parallel = True
    elif mode == "dp":
        config.parallel_config.data_parallel_size = 2
    elif mode == "dcp":
        config.parallel_config.decode_context_parallel_size = 2
    elif mode == "pcp":
        config.parallel_config.prefill_context_parallel_size = 2
    elif mode == "ubatch":
        config.parallel_config.use_ubatching = True
    elif mode == "lora":
        config.lora_config = object()
    elif mode == "dtype":
        config.model_config.dtype = torch.float16
    elif mode == "cpu":
        from vllm.platforms import current_platform

        monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    r = build()
    last = r.model.model.layers[-1].attn
    if mode == "fp8":
        last.fp8_kv = True
    elif mode == "cache":
        owner = r.model.model.layers[2].attn.pass_caches[-1]
        owner.kv_cache = owner.kv_cache.to(torch.uint8)
    elif mode == "missing_core":
        a = r.model.model.layers[1].attn
        a.conv_states.pop()
        a.pass_caches.pop()
    elif mode == "broadcast":
        last.kv_cache = last.kv_cache[:1].expand_as(last.kv_cache)
    elif mode == "pass":
        r.model.model.layers[2].attn.conv_states.pop()
    elif mode == "stride":
        last.q_side_splits[-1] = 0
    r.initialize_kv_cache()
    assert not len(r.jit_warmup_registry)


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "sm,units", [(80, 108), (86, 68), (89, 128), (90, 114), (90, 132), (120, 170)]
)
def test_rank_local_launches_match_native(runner, monkeypatch, tp, sm, units):
    from vllm.models.inkling2.nvidia.attention import Inkling2Attention
    from vllm.models.inkling2.nvidia.ops import attention, attention_sm90

    from vllm_rlt.models.inkling2 import attention_warmup as w

    config, build = runner
    config.parallel_config.tensor_parallel_size = config.parallel_config.world_size = tp
    config.device_info.sm, config.device_info.units = sm, units
    config.model_config.hf_text_config.num_loop_passes = 4
    r = build()
    r._loop_cudagraph_manager = _graphs(16, 32, 64, 512)
    r.initialize_kv_cache()
    # Intercept the pinned native launchers on meta tensors. No CUDA calls.
    native = {}

    class Probe:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                native[self.kernel] = w.triton_warmup_inputs(
                    self.kernel, *args, grid=grid, **kwargs
                )

            return launch

    monkeypatch.setattr(attention, "use_sm100_kernels", lambda: False)
    monkeypatch.setattr(attention_sm90, "_rel_attention_kernel", Probe(w._rel_attention_kernel))
    monkeypatch.setattr(
        attention, "_rel_decode_combine_kernel", Probe(w._rel_decode_combine_kernel)
    )

    def tensor(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, device="meta", dtype=dtype)

    def signature(call, *, merge):
        values = dict(call)
        values.pop("grid")
        for name, value in call.items():
            if isinstance(value, (torch.Tensor, w.TritonWarmupTensor)):
                values[name] = value.dtype
        if merge:
            for name in ("stride_gate", "stride_sink", "num_tokens", "num_actual_tokens"):
                values[name] = w._rep(values[name])
        else:
            values["num_tokens"] = values["num_tokens"] == 1
            values["num_splits"] = w._rep(values["num_splits"])
        return values

    cases = _cases(r, w._attention, w._attention_cases)
    merges = _cases(r, w._combine, w._combine_cases)
    assert cases and merges
    for layer in r.model.model.layers[:2]:
        a = layer.attn
        h, d = a.num_heads, a.head_dim
        # One six-token tail and one decode row. The native split count
        # depends on local KV heads, query length and device SM count.
        n, query, rows = 2, 6, 16
        splits = attention.plan_decode_attention(
            a.is_local, n, query, h, a.num_kv_heads, a.rel_extent
        )
        key_cache, value_cache = Inkling2Attention._split_kv_cache(a, a.kv_cache)
        projection = a.split_sizes if a.is_local else a.q_side_splits
        gate, sink = tensor(rows, sum(projection)).split(projection, dim=1)[2:4]
        attention.rel_decode_attention(
            tensor(rows, h, d),
            key_cache,
            value_cache,
            tensor(rows + 128, h, a.rel_extent + 256),
            gate,
            sink,
            tensor(rows, h * d),
            block_table=tensor(n, 72, dtype=torch.int32),
            cache_seqlens=tensor(n, dtype=torch.int32),
            cu_seqlens_q=tensor(n + 1, dtype=torch.int32),
            max_query_len=query,
            num_actual_tokens=n + query - 1,
            softmax_scale=d**-0.5,
            is_local=a.is_local,
            num_splits=splits,
        )
        call = native[w._rel_attention_kernel]
        # Triton ignores alignment for the attention token count. Both
        # merge counts and the projection strides specialize independently.
        assert any(signature(c, merge=False) == signature(call, merge=False) for c in cases)
        call = native[w._rel_decode_combine_kernel]
        assert any(signature(c, merge=True) == signature(call, merge=True) for c in merges)
    assert all(c["launch_pdl"] == (sm >= 90) for c in merges)


def test_capture_replaces_only_matching_keys(runner):
    from vllm_rlt.models.inkling2 import attention_warmup as w

    _, build = runner

    def signatures(decode, prefill):
        r = build()
        r._loop_cudagraph_manager = _graphs(*prefill, decode=decode)
        r.initialize_kv_cache()
        partial = {
            (c["WINDOW"], c["BLOCK_M"], w._rep(c["num_splits"]))
            for c in _cases(r, w._attention, w._attention_cases)
            if c["MODE"] == w.MODE_PARTIAL
        }
        keys = [
            (c["NUM_SPLITS"], c["BLOCK_D"], w._rep(c["num_actual_tokens"]), w._rep(c["num_tokens"]))
            for c in _cases(r, w._combine, w._combine_cases)
        ]
        assert len(keys) == len(set(keys))
        return partial, set(keys)

    # A single 16-token PIECEWISE dummy covers both partial 64-row tiles.
    # Decode widths 2 and 8 cover three exact small-tile merge classes.
    sizes = (16, 32, 64, 72, 512)
    before, exact = signatures((), sizes[1:])
    after, planned = signatures((2, 8), sizes)
    assert {(window, tile, key) for window, tile, key in before - after if tile > 16} == {
        (0, 64, w._rep(33)),
        (1024, 64, w._rep(9)),
    }
    assert (0, 64, w._rep(16)) in after
    for splits in (16, 9, 3):
        assert (splits, 32, w._rep(2), w._rep(2)) in exact - planned
    # 14 decode rows plus a two-token tail. This aligned merge is not
    # covered by a 16-request graph, whose global planner has 12 splits.
    assert (13, 32, w._rep(16), w._rep(16)) in planned


def test_decode_only_does_not_claim_piecewise_captures(runner):
    from vllm_rlt.models.inkling2 import attention_warmup as w

    _, build = runner
    r = build()
    r._loop_cudagraph_manager = _graphs(decode=(1, 2))
    r.initialize_kv_cache()
    assert any(
        c["BLOCK_M"] == 64 and c["num_splits"] == 33
        for c in _cases(r, w._attention, w._attention_cases)
    )
    assert all(
        c["num_tokens"] == c["num_actual_tokens"] for c in _cases(r, w._combine, w._combine_cases)
    )


def test_single_pass_and_owner_layout(runner):
    from vllm_rlt.models.inkling2 import attention_warmup as w

    config, build = runner
    config.model_config.hf_text_config.num_loop_passes = 1
    r = build()
    r.initialize_kv_cache()
    assert len(w._bound_layouts(r)) == 2
    config.model_config.hf_text_config.num_loop_passes = 2
    r = build()
    a = r.model.model.layers[1].attn
    a.pass_caches[0].kv_cache = torch.empty(3, 4, 32, 256, device="meta", dtype=torch.bfloat16)
    r.initialize_kv_cache()
    assert {c["PAGE"] for c in _cases(r, w._attention, w._attention_cases)} == {32, 64}


@pytest.mark.parametrize("sm,smem_kib", [(86, 100), (90, 228), (120, 100)])
def test_eager_router_geometry_and_backend(runner, monkeypatch, sm, smem_kib):
    from vllm import envs

    from vllm_rlt.models.inkling2 import prefill_warmup as w

    monkeypatch.setattr(envs, "VLLM_MOE_SKIP_PADDING", True)
    config, build = runner
    config.device_info.sm, config.device_info.smem = sm, smem_kib * 1024
    config.model_config.hf_text_config.n_routed_experts = 64
    config.model_config.hf_text_config.num_experts_per_tok = 4
    r = build()
    r.model_config.get_hidden_size = lambda: 2048
    r._loop_cudagraph_manager = _graphs(128)
    r.initialize_kv_cache()
    registry = r.jit_warmup_registry._registrations
    assert w._residual in registry
    if sm == 120:
        assert all(p not in registry for p in (w._router, w._select, w._combine))
        return
    router = _cases(r, w._router, w._router_cases)
    assert [c["num_stages"] for c in router] == [2 if smem_kib < 128 else 3, 2]
    assert all(c["launch_pdl"] == (sm >= 90) for c in router)
    assert all(
        (c["GROUPS"], c["E"], c["TOPK"]) == (2, 64, 4)
        for c in _cases(r, w._select, w._select_cases)
    )


@pytest.mark.parametrize("warmed_up", [True, False], ids=["complete", "partial"])
def test_rebinding_kv_invalidates_captures_and_input_owners(runner, monkeypatch, warmed_up):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.config import PrefillCapacity
    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.loop_execution import PreparedBatch

    _, build = runner
    r = build()
    r.initialize_kv_cache()
    monkeypatch.setattr(torch.cuda, "Stream", object)
    cfg = NS(
        compilation_config=NS(
            decode_cudagraph_capture_request_sizes=[1, 2],
            prefill_cudagraph_capture_token_sizes=[64, 128],
            max_cudagraph_capture_size=128,
            max_decode_cudagraph_capture_tokens=128,
        ),
        scheduler_config=NS(max_num_seqs=8, max_num_batched_tokens=128),
        model_config=r.model_config,
        additional_config={"rlt_prefill_capacities": [[128, 2]]},
    )
    graphs = r._loop_cudagraph_manager = LoopCudaGraphManager(cfg, CUDAGraphMode.FULL_AND_PIECEWISE)
    graphs.warmed_up = warmed_up
    graphs.entries["stale"] = object()
    graphs.prefill_plans[PrefillCapacity(128, 2)] = object()
    if warmed_up:
        graphs.captured_prefill_capacities = graphs.requested_prefill_capacities
    else:
        graphs._capture_inputs = object()
        graphs._capture_metadata = object()
        graphs._capture_stacks["stale"] = object()
    inputs = r._loop_input_builder
    inputs.single_logit_builder = object()
    inputs.tp_graph_padding = True
    inputs.prepared_batch = PreparedBatch((), None, None)
    r.initialize_kv_cache()
    assert inputs.prepared_batch is inputs.single_logit_builder is None
    assert not inputs.tp_graph_padding and not graphs.warmed_up
    assert graphs._capture_inputs is graphs._capture_metadata is None
    assert not graphs._capture_stacks
    assert (
        not graphs.prefill_plans and not graphs.entries and not graphs.captured_prefill_capacities
    )
    assert graphs.requested_prefill_capacities == (PrefillCapacity(128, 2),)
