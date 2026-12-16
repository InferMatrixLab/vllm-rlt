"""Checkpoint layout and vLLM configuration for SenseNova Loop."""

from math import isfinite
from typing import cast

from transformers import Qwen3_5Config, Qwen3_5TextConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.models.config import Qwen3_5ForConditionalGenerationConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_rlt.config import LoopRuntimeConfig

ARCHITECTURE = "SenseNovaLoopForConditionalGeneration"
MODEL_TYPE = "sensenova_loop"


class SenseNovaLoopConfig(Qwen3_5Config):
    model_type = MODEL_TYPE

    def __init__(self, loop_settings=None, mhc=None, physical_layer_types=None, **kwargs):
        super().__init__(**kwargs)
        self.loop_settings = loop_settings
        self.mhc = mhc
        # Keep the physical layout across repeated get_text_config calls and serialization.
        text = cast(Qwen3_5TextConfig, self.text_config)
        self.physical_layer_types = list(
            (text.layer_types or []) if physical_layer_types is None else physical_layer_types
        )
        if physical_layer_types is None and len(self.physical_layer_types) != (
            text.num_hidden_layers
        ):
            raise ValueError("SenseNova layer_types must describe the physical layers")

    def get_text_config(self, decoder=None, encoder=None):
        text = super().get_text_config(decoder=decoder, encoder=encoder)
        if not hasattr(self, "physical_layer_types") or self.loop_settings is None:
            return text
        if not isinstance(self.loop_settings, dict):
            raise ValueError("SenseNova loop_settings must be a mapping")
        start, end, count = (self.loop_settings.get(k) for k in ("start", "end", "eval_count"))
        layer_types = self.physical_layer_types
        if (
            type(start) is not int
            or type(end) is not int
            or type(count) is not int
            or not 0 < start < end < len(layer_types)
            or count < 1
            or self.loop_settings.get("counts") != [count]
            or self.loop_settings.get("use_gate", False)
            or set(layer_types) - {"linear_attention", "full_attention"}
            or "full_attention" not in layer_types
        ):
            raise ValueError("SenseNova Loop requires a fixed depth and valid Prelude/Core/Coda")
        if self.mhc is not None:
            self._validate_mhc(start, end, len(layer_types))
        visits = tuple(range(start)) + tuple(range(start, end)) * count
        visits += tuple(range(end, len(layer_types)))
        text.num_hidden_layers = len(visits)
        text.layer_types = [layer_types[index] for index in visits]
        text.sensenova_layer_visits = visits
        return text

    def _validate_mhc(self, start, end, num_layers):
        mhc = self.mhc
        if not isinstance(mhc, dict):
            raise ValueError("SenseNova mhc must be a mapping")
        first, last, streams, iterations = (
            mhc.get(k) for k in ("start", "end", "streams", "iterations")
        )
        scale = mhc.get("pre_scale", 1.0)
        phases = ((0, start), (start, end), (end, num_layers))
        if (
            type(first) is not int
            or type(last) is not int
            or type(streams) is not int
            or type(iterations) is not int
            or streams not in (2, 4)
            or iterations < 1
            or type(mhc.get("fixed_identity")) is not bool
            or not isinstance(scale, (int, float))
            or not isfinite(scale)
            or scale <= 0
            or not any(left <= first < last <= right for left, right in phases)
        ):
            raise ValueError("Invalid SenseNova mHC settings or range crossing a loop boundary")


class SenseNovaLoopRuntimeConfig(Qwen3_5ForConditionalGenerationConfig):
    @staticmethod
    def verify_and_update_model_config(model_config):
        if not getattr(model_config.hf_text_config, "sensenova_layer_visits", None):
            raise ValueError("SenseNova Loop requires explicit loop_settings")

    @staticmethod
    def verify_and_update_config(vllm_config):
        parallel = vllm_config.parallel_config
        model = vllm_config.model_config
        cache = vllm_config.cache_config
        offload = vllm_config.offload_config
        scheduler = vllm_config.scheduler_config
        options = LoopRuntimeConfig.from_additional_config(vllm_config.additional_config)
        mode = vllm_config.compilation_config.cudagraph_mode
        if options.sensenova_cdb:
            loop = model.hf_config.loop_settings
            mhc = model.hf_config.mhc
            if mhc is None or any(mhc[key] != loop[key] for key in ("start", "end")):
                raise ValueError("SenseNova CDB requires mHC across its full Core interval")
        if mode not in (None, CUDAGraphMode.NONE) and not model.enforce_eager:
            if mode is not CUDAGraphMode.FULL_DECODE_ONLY:
                raise ValueError("SenseNova CUDA Graphs require FULL_DECODE_ONLY mode")
            if vllm_config.attention_config.backend is not AttentionBackendEnum.TRITON_ATTN:
                raise ValueError("SenseNova CUDA Graphs require --attention-backend TRITON_ATTN")
        if cache.enable_prefix_caching or scheduler.disable_hybrid_kv_cache_manager:
            raise ValueError(
                "SenseNova Loop requires hybrid KV cache and --no-enable-prefix-caching"
            )
        if (
            parallel.world_size != 1
            or parallel.data_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
        ):
            raise ValueError("SenseNova Loop requires a single GPU")
        if (
            model.quantization is not None
            or vllm_config.speculative_config is not None
            or options.self_speculation
            or vllm_config.lora_config is not None
            or vllm_config.kv_transfer_config is not None
            or cache.use_replayssm
            or offload.uva.cpu_offload_gb > 0
            or offload.prefetch.offload_group_size > 0
            or vllm_config.load_config.load_format in ("sharded_state", "runai_streamer_sharded")
            or getattr(model.hf_text_config, "layer_scale", False)
        ):
            raise ValueError(
                "SenseNova Loop supports unquantized inference with the original "
                "checkpoint and without speculation, LoRA, KV transfer, ReplaySSM or offload"
            )
        Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(vllm_config)
