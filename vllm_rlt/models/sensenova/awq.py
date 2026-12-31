# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Row-major INT4 embedding for the published SenseNova AWQ checkpoint."""

import torch
from torch import nn
from torch.nn import functional as F
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.utils import set_weight_attrs


# Layout adapted from vLLM (Apache-2.0).
# https://github.com/vllm-project/vllm/pull/64832
class SenseNovaAWQEmbedding(QuantizeMethodBase):
    def __init__(self, group_size: int):
        self.group_size = group_size

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        if input_size % (8 * self.group_size):
            raise ValueError("SenseNova AWQ embedding dimensions are misaligned")
        rows = sum(output_partition_sizes)
        groups = input_size // self.group_size
        for name, columns, dtype in (
            ("qweight", input_size // 8, torch.int32),
            ("qzeros", groups // 8, torch.int32),
            ("scales", groups, torch.float32),
        ):
            param = nn.Parameter(torch.empty(rows, columns, dtype=dtype), requires_grad=False)
            set_weight_attrs(param, {"output_dim": 0, **extra_weight_attrs})
            layer.register_parameter(name, param)

    def embedding(self, layer, input_):
        shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=input_.device)

        def unpack(table):
            words = F.embedding(input_, table)
            return ((words.unsqueeze(-1) >> shifts) & 15).flatten(-2)

        groups = layer.embedding_dim // self.group_size
        weights = unpack(layer.qweight).unflatten(-1, (groups, self.group_size))
        zeros = unpack(layer.qzeros).unsqueeze(-1)
        scales = F.embedding(input_, layer.scales).unsqueeze(-1)
        return ((weights - zeros) * scales).flatten(-2).to(layer.params_dtype)

    def apply(self, layer, x, bias=None):
        raise NotImplementedError("SenseNova AWQ embeddings only support lookup")


def awq_embedding_method(quant_config, *, tie_word_embeddings):
    if not isinstance(quant_config, AutoAWQConfig):
        return None
    embedding = quant_config.full_config.get("embedding")
    if embedding is None:
        return None
    if not isinstance(embedding, dict):
        raise ValueError("SenseNova AWQ requires an embedding configuration object")
    group_size = embedding.get("group_size")
    if (
        embedding.get("layout") != "row_major"
        or embedding.get("bits") != 4
        or embedding.get("zero_point") is not True
        or type(group_size) is not int
        or group_size <= 0
        or tie_word_embeddings
    ):
        raise ValueError("SenseNova AWQ requires untied row-major INT4 embeddings with zero points")
    return SenseNovaAWQEmbedding(group_size)
