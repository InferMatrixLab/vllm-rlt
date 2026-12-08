# RLT SiLU-and-Mul

The optional native implementation is in
[`csrc/activation/silu_and_mul.cu`](../csrc/activation/silu_and_mul.cu).
[`vllm_rlt/ops/silu_and_mul.py`](../vllm_rlt/ops/silu_and_mul.py) registers the
PyTorch operator, provides a Torch reference and adapts the packed vLLM MLP
input to its two-tensor interface.

## Build the standalone operator

From the CUDA-enabled vLLM environment, install with the CUDA toolkit,
`nvcc`, and the target GPU visible to PyTorch:

```bash
python -m pip install --no-deps --no-build-isolation -e .
```

`TORCH_CUDA_ARCH_LIST` can specify a target when building without a visible
GPU. Verify the built operator with
`python -c 'from vllm_rlt.ops._extension import load_extension; load_extension()'`.

Ouro serving uses vLLM's packed SiLU-and-multiply activation. The RLT
operator is available for direct use and kernel benchmarks.
[Extension loading](../vllm_rlt/ops/_extension.py) ·
[Ouro recipe](model-recipes.md#ouro-14b)

vLLM's gate/up projection produces one packed tensor. Unpacking it into
contiguous tensors may copy data for multiple rows. Run
`python -m benchmarks.kernels.silu_and_mul --help` for the two-input kernel
benchmark. End-to-end performance also depends on the projection layout and
the cost of those copies.
