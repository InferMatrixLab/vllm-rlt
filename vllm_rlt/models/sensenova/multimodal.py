"""SenseNova vision tower for full-depth image and video generation."""

from torch import nn
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5ProcessingInfo,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.tokenizers.registry import cached_tokenizer_from_config

from vllm_rlt.models.sensenova.model import LoopSenseNovaForConditionalGeneration


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class SenseNovaLoopVLForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Use Qwen3.5 media processing with SenseNova's shared two-pass decoder."""

    rlt_loop_ops = True
    get_model_state_cls = staticmethod(LoopSenseNovaForConditionalGeneration.get_model_state_cls)

    def __init__(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        self.model_config = vllm_config.model_config
        self.config = config = vllm_config.model_config.hf_config
        vision = config.vision_config
        self.multimodal_config = self.model_config.get_multimodal_config()
        self.use_data_parallel = self.multimodal_config.mm_encoder_tp_mode == "data"
        self._init_video_pruning(self.multimodal_config)
        self._tokenizer = cached_tokenizer_from_config(self.model_config)
        self.use_deepstack = False
        self.deepstack_num_level = 0
        self.visual_dim = vision.out_hidden_size
        self.multiscale_dim = 0
        if vision.deepstack_visual_indexes:
            raise ValueError("SenseNova Loop requires a vision tower without DeepStack")
        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                vision,
                norm_eps=getattr(self.config, "rms_norm_eps", 1e-6),
                quant_config=vllm_config.quant_config,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )
        with self._mark_language_model(vllm_config):
            # The inherited annotation names Qwen3's concrete text class.
            self.language_model = LoopSenseNovaForConditionalGeneration(  # type: ignore[assignment]
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "language_model")
            )
        self.core_cache_names = self.language_model.core_cache_names
        self.rlt_partition_core_variants = self.language_model.rlt_partition_core_variants

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs
    ):
        return self.language_model(input_ids, positions, intermediate_tensors, inputs_embeds)
