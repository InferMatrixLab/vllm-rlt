"""Instance-local Inkling controller adaptation for the pinned vLLM loop model."""

from types import MethodType

import torch
from vllm.logger import init_logger
from vllm.models.inkling2.nvidia.loop import (
    LOOP_STREAMS,
    Inkling2LoopDecoderLayer,
    Inkling2LoopModel,
    blend_rms_norm,
    pair_rms_norm,
)

from vllm_rlt.config import INKLING_MINI_CORE, INKLING_MINI_HIDDEN_SIZE
from vllm_rlt.ops.batch_invariant_bmm import bmm_batch_invariant

logger = init_logger(__name__)


def _batch_invariant_blend(
    self: Inkling2LoopDecoderLayer,
    streams: slice,
    dest: torch.Tensor,
    message: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """Blend the selected streams using BI BF16 down and direct FP32 up projections.

    Mirrors the SM86/SM90 branch at vLLM 6b013f57739fd3d7d3d009921b5391b27825cc49.
    Re-audit normalization, dtypes, weight layout and device branches on upgrades.
    """
    pair = pair_rms_norm(dest, message)
    hidden = bmm_batch_invariant(pair, self.controller_down[streams].transpose(1, 2))
    gain_forget = torch.bmm(
        hidden, self.controller_gain_forget[streams].transpose(1, 2), out_dtype=torch.float32
    )
    return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)


def configure_model_controllers(model: Inkling2LoopModel, device: torch.device) -> None:
    """Bind the loaded instance once, before first forward and graph capture."""
    streams, rank, pair_width = len(LOOP_STREAMS), 64, 2 * INKLING_MINI_HIDDEN_SIZE
    if model.loop_core != INKLING_MINI_CORE:
        raise ValueError("Unsupported Inkling loop core")
    layers = [model.layers[i] for i in model.loop_core]
    for layer in layers:
        if type(layer) is not Inkling2LoopDecoderLayer:
            raise ValueError("Unexpected Inkling loop core layer")
        override = vars(layer).get("blend")
        if "blend" in vars(layer) and not (
            isinstance(override, MethodType)
            and override.__self__ is layer
            and override.__func__ is _batch_invariant_blend
        ):
            raise ValueError("Conflicting instance-level Inkling blend override")
        for weight, shape in (
            (layer.controller_down, (streams, rank, pair_width)),
            (layer.controller_gain_forget, (streams, pair_width, rank)),
        ):
            if weight.shape != shape or weight.dtype != torch.bfloat16 or weight.device != device:
                raise ValueError("Incompatible Inkling controller weights")
    for layer in layers:
        if "blend" not in vars(layer):
            layer.blend = MethodType(_batch_invariant_blend, layer)
    logger.info("Configured %d Inkling controllers with vLLM #69655 BI BMM", len(layers))
