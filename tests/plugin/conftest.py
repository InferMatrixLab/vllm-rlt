"""Fixtures shared by the plugin scheduler tests."""

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def scheduler_factory():
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup

    from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
    from vllm_rlt.core.scheduler import LoopScheduler

    def make(
        async_scheduling=False,
        *,
        prefix=False,
        ouro=False,
        speculate=False,
        pipeline=False,
        prefill_lookahead=False,
        shared_kv=False,
        long_prefill_token_threshold=0,
        prefill_window=None,
        policy="fcfs",
        split_prefill_coda=False,
        merge_decode_core=False,
        decode_graph_sizes=(),
        max_num_seqs=4,
        max_num_batched_tokens=16,
        additional_config=None,
    ):
        text = SimpleNamespace(
            model_type="inkling2_model",
            num_loop_passes=3,
            loop_config={"is_varloop": True},
            loop_share_cache=shared_kv,
        )
        if ouro:
            text = SimpleNamespace(model_type="ouro", total_ut_steps=4)
        config = SimpleNamespace(
            scheduler_config=SimpleNamespace(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
                async_scheduling=async_scheduling,
                policy=policy,
                long_prefill_token_threshold=long_prefill_token_threshold,
            ),
            model_config=SimpleNamespace(hf_text_config=text, max_model_len=64),
            cache_config=SimpleNamespace(enable_prefix_caching=prefix),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                use_ubatching=False,
            ),
            kv_transfer_config=None,
            lora_config=None,
            speculative_config=None,
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
                decode_cudagraph_capture_request_sizes=decode_graph_sizes,
                prefill_cudagraph_capture_token_sizes=(4, 8, 16),
                max_cudagraph_capture_size=max(decode_graph_sizes, default=0),
                max_decode_cudagraph_capture_tokens=None,
            ),
            additional_config={
                **({"rlt_prefill_window": prefill_window} if prefill_window else {}),
                "rlt_self_speculation": speculate,
                "rlt_decode_pipeline": pipeline,
                "rlt_async_prefill_lookahead": prefill_lookahead,
                "rlt_merge_decode_core": merge_decode_core,
                "rlt_split_prefill_coda": split_prefill_coda,
                **(additional_config or {}),
            },
        )
        spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=64, dtype=torch.float16)
        group = KVCacheGroup.from_layers({"test": FullAttentionManager.layer_config(spec)})
        scheduler_cls = LoopAsyncScheduler if async_scheduling else LoopScheduler
        return scheduler_cls(config, KVCacheConfig(64, [], [group]), None, 4, 4)

    return make


@pytest.fixture
def make_v1(scheduler_factory):
    def make(*, tokens=64, slots=64, **kwargs):
        options = {
            "rlt_scheduler_policy": "v1",
            "rlt_mixed_core": True,
            **kwargs.pop("additional_config", {}),
        }
        return scheduler_factory(
            max_num_seqs=slots, max_num_batched_tokens=tokens, additional_config=options, **kwargs
        )

    return make
