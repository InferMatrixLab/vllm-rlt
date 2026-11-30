"""MLP activation operators and their unfused correctness reference."""

import torch
import torch.nn.functional as F

from vllm_rlt.kernels._extension import try_load_extension


def _validate_inputs(gate: torch.Tensor, up: torch.Tensor) -> None:
    if gate.shape != up.shape:
        raise ValueError("silu_and_mul expects inputs with the same shape")
    if gate.device != up.device:
        raise ValueError("silu_and_mul expects inputs on the same device")
    if gate.dtype != up.dtype:
        raise TypeError("silu_and_mul expects inputs with the same dtype")
    if gate.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError("silu_and_mul supports float32, float16 and bfloat16")


def silu_and_mul_reference(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute ``F.silu(gate) * up`` without broadcasting or modifying either input.

    Inputs have equal shape, dtype and device. The result has the same shape,
    dtype and device and owns new storage. Noncontiguous inputs are supported
    by this reference; the native entry requires contiguous inputs.
    """
    _validate_inputs(gate, up)
    return F.silu(gate) * up


def silu_mul_and_justnorm_reference(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute Dory's rounded SiLU product followed by unit-L2 normalization."""
    _validate_inputs(gate, up)
    if gate.ndim == 0:
        raise ValueError("silu_mul_and_justnorm expects at least one dimension")
    mixed = (F.silu(gate.float()) * up.float()).to(gate.dtype)
    value = mixed.float()
    return (value * torch.rsqrt(value.square().sum(dim=-1, keepdim=True) + 1e-6)).to(
        mixed.dtype
    )


# Keep the library alive: Python registrations are removed when it is destroyed.
# Native CUDA takes precedence over the composite Torch implementation; CPU and
# installations without the optional extension use the same schema and fallback.
_library = torch.library.Library("vllm_rlt", "FRAGMENT")
if not try_load_extension():
    _library.define("silu_and_mul(Tensor gate, Tensor up) -> Tensor")
    _library.define("silu_mul_and_justnorm(Tensor gate, Tensor up) -> Tensor")

_library.impl("silu_and_mul", silu_and_mul_reference, "CompositeExplicitAutograd")
_library.impl(
    "silu_mul_and_justnorm",
    silu_mul_and_justnorm_reference,
    "CompositeExplicitAutograd",
)

silu_and_mul = torch.ops.vllm_rlt.silu_and_mul
silu_mul_and_justnorm = torch.ops.vllm_rlt.silu_mul_and_justnorm
