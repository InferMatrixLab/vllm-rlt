"""Register native and Torch kernels once without initializing a GPU."""

from .activation import silu_and_mul, silu_mul_and_justnorm

__all__ = ["silu_and_mul", "silu_mul_and_justnorm"]
