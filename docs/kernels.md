# RLT SiLU-and-Mul

The optional native implementation is in
[`csrc/activation/silu_and_mul.cu`](../csrc/activation/silu_and_mul.cu).
[`vllm_rlt/ops/silu_and_mul.py`](../vllm_rlt/ops/silu_and_mul.py) registers the
PyTorch operator, provides a Torch reference and adapts the packed vLLM MLP
input to its two-tensor interface.

## Use in Ouro

From the CUDA-enabled vLLM environment, install with the CUDA toolkit,
`nvcc`, and the target GPU visible to PyTorch:

```bash
python -m pip install --no-deps --no-build-isolation -e .
```

`TORCH_CUDA_ARCH_LIST` can specify a target when building without a visible
GPU. Verify the built operator with
`python -c 'from vllm_rlt.ops._extension import load_extension; load_extension()'`.

Ouro selects the RLT activation automatically for unquantized CUDA models
in FP16, BF16, or FP32 when the native extension is installed. Other
configurations retain vLLM's activation. The choice is automatic and
does not require a serving flag. A missing optional module uses the
upstream activation. An existing native module that fails to import
still needs its build or dependency issue resolved.
[Extension loading](../vllm_rlt/ops/_extension.py) ·
[Ouro recipe](model-recipes.md#ouro-14b)

vLLM's gate/up projection produces one packed tensor. Unpacking it into
contiguous tensors may copy data for multiple rows. Run
`python -m benchmarks.kernels.silu_and_mul --help` for the two-input kernel
benchmark. End-to-end performance also depends on the projection layout and
the cost of those copies.
