"""Fixtures shared by plugin tests."""

from contextlib import ExitStack
from dataclasses import replace
from importlib.util import find_spec
from math import gcd, lcm
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


@pytest.fixture(autouse=True)
def registered_loop_layouts(monkeypatch):
    from vllm_rlt.core import loop_types
    from vllm_rlt.plugin import register_loop_layouts

    monkeypatch.setattr(loop_types, "_LOOP_LAYOUT_BUILDERS", {})
    register_loop_layouts()


@pytest.fixture
def scheduler_config_factory():
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1 import kv_cache_interface as kvi
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import KVCacheConfig

    def make(
        async_scheduling=False,
        *,
        async_scheduling_depth=2,
        prefix=False,
        ouro=False,
        text_config=None,
        architecture=None,
        speculate=None,
        shared_kv=False,
        long_prefill_token_threshold=0,
        long_prefill_token_threshold_adaptive=False,
        policy="fcfs",
        decode_graph_sizes=(),
        max_num_seqs=4,
        max_num_batched_tokens=16,
        max_model_len=64,
        num_kv_blocks=64,
        reserve_full_input=True,
        additional_config=None,
        sliding_window=None,
        block_size=4,
        sliding_window_block_size=None,
        num_loops=3,
        sensenova_config=None,
    ):
        if text_config is not None and ouro:
            raise ValueError("pass either text_config or ouro=True")
        if text_config is not None:
            if architecture is None:
                raise ValueError("pass architecture with a custom text_config")
            text = text_config
        elif ouro:
            text = SimpleNamespace(model_type="ouro", total_ut_steps=4)
        else:
            text = SimpleNamespace(
                model_type="inkling2_model",
                num_loop_passes=num_loops,
                loop_config={"is_varloop": True},
                loop_share_cache=shared_kv,
            )
        if architecture is None:
            architecture = "OuroForCausalLM" if ouro else "Inkling2LoopForConditionalGeneration"
        merged_additional = dict(additional_config or {})
        if speculate is not None:
            merged_additional = {"rlt_self_speculation": speculate, **merged_additional}
        config = SimpleNamespace(
            scheduler_config=SimpleNamespace(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
                async_scheduling=async_scheduling,
                async_scheduling_depth=async_scheduling_depth,
                policy=policy,
                long_prefill_token_threshold=long_prefill_token_threshold,
                scheduler_reserve_full_isl=reserve_full_input,
                long_prefill_token_threshold_adaptive=long_prefill_token_threshold_adaptive,
            ),
            model_config=SimpleNamespace(
                architecture=architecture,
                hf_text_config=text,
                max_model_len=max_model_len,
                return_sampling_mask=False,
                supports_multimodal_inputs=False,
            ),
            cache_config=SimpleNamespace(enable_prefix_caching=prefix),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=1,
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
            additional_config=merged_additional,
        )
        spec = kvi.AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.float16
        )
        if hasattr(kvi, "KVCacheGroup"):
            groups = [
                kvi.KVCacheGroup.from_layers({"test": FullAttentionManager.layer_config(spec)})
            ]
            if sliding_window is not None:
                window_spec = replace(spec, block_size=sliding_window_block_size or block_size)
                groups.append(
                    kvi.KVCacheGroup.from_layers(
                        {
                            "window": SlidingWindowManager.layer_config(
                                window_spec, sliding_window=sliding_window
                            )
                        }
                    )
                )
        else:
            groups = [
                kvi.KVCacheGroupSpec(
                    ["test"],
                    kvi.FullAttentionSpec(
                        block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.float16
                    ),
                )
            ]
            if sliding_window is not None:
                groups.append(
                    kvi.KVCacheGroupSpec(
                        ["window"],
                        kvi.SlidingWindowSpec(
                            block_size=sliding_window_block_size or block_size,
                            num_kv_heads=1,
                            head_size=64,
                            dtype=torch.float16,
                            sliding_window=sliding_window,
                        ),
                    )
                )
        if sensenova_config is not None:
            config.model_config.architecture = sensenova_config.architectures[0]
            config.model_config.hf_config = sensenova_config
            config.model_config.hf_text_config = sensenova_config.get_text_config()
            state = kvi.MambaSpec(
                block_size=max_model_len, shapes=((4, 4),), dtypes=(torch.float32,)
            )
            if hasattr(kvi, "KVCacheGroup"):
                from vllm.v1.core.single_type_kv_cache_manager import MambaManager

                groups.append(
                    kvi.KVCacheGroup.from_layers({"gdn": MambaManager.layer_config(state)})
                )
            else:
                groups.append(kvi.KVCacheGroupSpec(["gdn"], state))
        kv_config = KVCacheConfig(num_kv_blocks, [], groups)
        if sensenova_config is not None:
            # Engine KV planning sets this flag for GDN in vLLM 0.36.
            kv_config.needs_kv_cache_zeroing = True
        return config, kv_config

    return make


@pytest.fixture
def scheduler_factory(scheduler_config_factory):
    from vllm_rlt.config import LoopRuntimeConfig
    from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
    from vllm_rlt.core.scheduler import LoopScheduler

    def make(
        async_scheduling=False,
        *,
        async_scheduling_depth=2,
        prefix=False,
        ouro=False,
        text_config=None,
        architecture=None,
        speculate=False,
        pipeline=False,
        prefill_lookahead=False,
        shared_kv=False,
        long_prefill_token_threshold=0,
        long_prefill_token_threshold_adaptive=False,
        prefill_window=None,
        policy="fcfs",
        split_prefill_coda=False,
        decode_graph_sizes=(),
        max_num_seqs=4,
        max_num_batched_tokens=16,
        max_model_len=64,
        num_kv_blocks=64,
        reserve_full_input=True,
        additional_config=None,
        runtime_overrides=None,
        sliding_window=None,
        block_size=4,
        sliding_window_block_size=None,
        num_loops=3,
        sensenova_config=None,
        collect_stats=False,
    ):
        config, kv_cache_config = scheduler_config_factory(
            async_scheduling=async_scheduling,
            async_scheduling_depth=async_scheduling_depth,
            prefix=prefix,
            ouro=ouro,
            text_config=text_config,
            architecture=architecture,
            speculate=speculate,
            shared_kv=shared_kv,
            long_prefill_token_threshold=long_prefill_token_threshold,
            long_prefill_token_threshold_adaptive=long_prefill_token_threshold_adaptive,
            policy=policy,
            decode_graph_sizes=decode_graph_sizes,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=max_model_len,
            num_kv_blocks=num_kv_blocks,
            reserve_full_input=reserve_full_input,
            additional_config=additional_config,
            sliding_window=sliding_window,
            block_size=block_size,
            sliding_window_block_size=sliding_window_block_size,
            num_loops=num_loops,
            sensenova_config=sensenova_config,
        )
        block_sizes = tuple(
            getattr(
                group,
                "block_size",
                getattr(getattr(group, "kv_cache_spec", None), "block_size", block_size),
            )
            for group in kv_cache_config.kv_cache_groups
        )
        scheduler_block_size = lcm(*block_sizes) if sensenova_config is not None else block_size
        scheduler_cls = LoopAsyncScheduler if async_scheduling else LoopScheduler
        overrides = {
            "prefill_window": prefill_window,
            "decode_pipeline": pipeline,
            "async_prefill_lookahead": prefill_lookahead,
            "split_prefill_coda": split_prefill_coda,
            **(runtime_overrides or {}),
        }
        options = replace(
            LoopRuntimeConfig.from_additional_config(config.additional_config), **overrides
        )
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(LoopRuntimeConfig, "from_additional_config", return_value=options)
            )
            if find_spec("vllm.models.glm_loop") is None:
                import vllm_rlt.models.glm_loop.layout as glm_layout

                stack.enter_context(
                    patch.object(
                        glm_layout,
                        "resolve_rlt_glm_loop_layout",
                        side_effect=lambda cfg: SimpleNamespace(
                            cycles=int(getattr(cfg, "loop_cycles", 2)),
                            prelude_layers=int(getattr(cfg, "loop_prelude_layers", 26)),
                            coda_layers=int(getattr(cfg, "loop_coda_layers", 24)),
                        ),
                    )
                )
            return scheduler_cls(
                config,
                kv_cache_config,
                None,
                scheduler_block_size,
                gcd(*block_sizes),
                collect_stats=collect_stats,
            )

    return make


@pytest.fixture
def batch_scheduler_factory(scheduler_factory):
    def make(*, tokens=64, slots=64, **kwargs):
        return scheduler_factory(max_num_seqs=slots, max_num_batched_tokens=tokens, **kwargs)

    return make


@pytest.fixture(scope="session", autouse=True)
def inkling_cpu_imports():
    with pytest.MonkeyPatch.context() as patch:
        if find_spec("vllm") is not None:
            from vllm.triton_utils import HAS_TRITON, gl, gluon, triton

            if not HAS_TRITON and not hasattr(gl, "nvidia"):
                # Pinned Inkling resolves these symbols at import in CPU graph tests.
                patch.setattr(gl, "nvidia", SimpleNamespace(blackwell=object()), raising=False)
                patch.setattr(gluon, "jit", triton.jit, raising=False)
        yield


@pytest.fixture
def sensenova_checkpoint():
    return {
        "model_type": "sensenova_loop",
        "architectures": ["SenseNovaLoopForConditionalGeneration"],
        "auto_map": {"AutoConfig": "modeling_sensenova_loop.SenseNovaLoopConfig"},
        "loop_settings": {"start": 4, "end": 28, "eval_count": 2, "counts": [2]},
        "mhc": {"start": 4, "end": 28, "streams": 2, "iterations": 20, "fixed_identity": False},
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 32,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 8,
        },
    }
