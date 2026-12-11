"""Instance-local Inkling controller adaptation for the pinned vLLM loop model."""

from types import MethodType

import torch
from vllm.logger import init_logger
from vllm.models.inkling2.nvidia.loop import Inkling2LoopDecoderLayer, blend_rms_norm, pair_rms_norm

from vllm_rlt.ops.batch_invariant_bmm import bmm_batch_invariant

logger = init_logger(__name__)


def _batch_invariant_blend(self, streams, dest, message, norm_weight, norm_eps):
    pair = pair_rms_norm(dest, message)
    hidden = bmm_batch_invariant(pair, self.controller_down[streams].transpose(1, 2))
    gain_forget = torch.bmm(
        hidden, self.controller_gain_forget[streams].transpose(1, 2), out_dtype=torch.float32
    )
    return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)


def configure_model_controllers(model, device):
    if model.loop_core != range(6, 18):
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
            (layer.controller_down, (4, 64, 4608)),
            (layer.controller_gain_forget, (4, 4608, 64)),
        ):
            if weight.shape != shape or weight.dtype != torch.bfloat16 or weight.device != device:
                raise ValueError("Incompatible Inkling controller weights")
    for layer in layers:
        if "blend" not in vars(layer):
            layer.blend = MethodType(_batch_invariant_blend, layer)
    logger.info("Configured %d Inkling controllers with vLLM #69655 BI BMM", len(layers))
