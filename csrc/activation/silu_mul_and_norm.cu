// SPDX-License-Identifier: Apache-2.0
#include "../ops.h"

#include <ATen/core/grad_mode.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

namespace vllm_rlt {
namespace {

constexpr int kWarpSize = 32;
constexpr int kThreads = 256;
constexpr float kJustNormEps = 1.0e-6f;

__device__ __forceinline__ float silu(float value) {
  return value / (1.0f + expf(-value));
}

template <typename T>
struct Math;

template <>
struct Math<float> {
  __device__ static float to_float(float value) { return value; }
  __device__ static float from_float(float value) { return value; }
};

template <>
struct Math<__half> {
  __device__ static float to_float(__half value) { return __half2float(value); }
  __device__ static __half from_float(float value) { return __float2half_rn(value); }
};

template <>
struct Math<__nv_bfloat16> {
  __device__ static float to_float(__nv_bfloat16 value) { return __bfloat162float(value); }
  __device__ static __nv_bfloat16 from_float(float value) {
    return __float2bfloat16_rn(value);
  }
};

template <typename T>
__device__ __forceinline__ T silu_mul(T gate, T up) {
  // Dory computes SiLU and the product in FP32, then rounds the mixed value
  // back to the projection dtype before applying justnorm.
  const float value = silu(Math<T>::to_float(gate)) * Math<T>::to_float(up);
  return Math<T>::from_float(value);
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

template <typename T>
__global__ void silu_mul_and_justnorm_kernel(const T* gate, const T* up, T* out,
                                              int64_t rows, int64_t hidden_dim,
                                              int64_t gate_row_stride,
                                              int64_t up_row_stride) {
  constexpr int kNumWarps = kThreads / kWarpSize;
  __shared__ float warp_sums[kNumWarps];
  __shared__ float row_sum;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }

  const T* gate_row = gate + row * gate_row_stride;
  const T* up_row = up + row * up_row_stride;
  T* out_row = out + row * hidden_dim;

  float sum = 0.0f;
  for (int64_t column = threadIdx.x; column < hidden_dim; column += kThreads) {
    const T value = silu_mul(gate_row[column], up_row[column]);
    // Use the output as staging storage. This avoids retaining a wide row in
    // registers and preserves the SiLU product's dtype rounding boundary.
    out_row[column] = value;
    const float value_f = Math<T>::to_float(value);
    sum += value_f * value_f;
  }

  sum = warp_reduce_sum(sum);
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  if (lane == 0) {
    warp_sums[warp] = sum;
  }
  __syncthreads();

  if (warp == 0) {
    float block_sum = lane < kNumWarps ? warp_sums[lane] : 0.0f;
    block_sum = warp_reduce_sum(block_sum);
    if (lane == 0) {
      row_sum = block_sum;
    }
  }
  __syncthreads();

  const float inverse_norm = rsqrtf(row_sum + kJustNormEps);
  for (int64_t column = threadIdx.x; column < hidden_dim; column += kThreads) {
    const float value = Math<T>::to_float(out_row[column]);
    out_row[column] = Math<T>::from_float(value * inverse_norm);
  }
}

template <typename T>
void launch(const at::Tensor& gate, const at::Tensor& up, at::Tensor& out,
            int64_t rows, int64_t hidden_dim, int64_t gate_row_stride,
            int64_t up_row_stride) {
  const auto stream = at::cuda::getCurrentCUDAStream(gate.get_device());
  const auto* gate_ptr = reinterpret_cast<const T*>(gate.const_data_ptr());
  const auto* up_ptr = reinterpret_cast<const T*>(up.const_data_ptr());
  auto* out_ptr = reinterpret_cast<T*>(out.mutable_data_ptr());
  silu_mul_and_justnorm_kernel<T><<<static_cast<unsigned int>(rows), kThreads, 0,
                                    stream>>>(gate_ptr, up_ptr, out_ptr, rows,
                                              hidden_dim, gate_row_stride,
                                              up_row_stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

bool rows_are_collapsible(const at::Tensor& input) {
  if (input.stride(-1) != 1) {
    return false;
  }
  for (int64_t dim = input.dim() - 2; dim > 0; --dim) {
    if (input.stride(dim - 1) != input.stride(dim) * input.size(dim)) {
      return false;
    }
  }
  return true;
}

int64_t row_stride(const at::Tensor& input) {
  return input.dim() == 1 ? input.size(0) : input.stride(input.dim() - 2);
}

}  // namespace

at::Tensor silu_mul_and_justnorm_cuda(const at::Tensor& gate, const at::Tensor& up) {
  TORCH_CHECK(gate.is_cuda() && up.is_cuda(),
              "silu_mul_and_justnorm expects CUDA inputs");
  TORCH_CHECK(gate.device() == up.device(),
              "silu_mul_and_justnorm expects inputs on the same device");
  TORCH_CHECK(gate.sizes() == up.sizes(),
              "silu_mul_and_justnorm expects inputs with the same shape");
  TORCH_CHECK(gate.dim() > 0, "silu_mul_and_justnorm expects at least one dimension");
  TORCH_CHECK(gate.scalar_type() == up.scalar_type(),
              "silu_mul_and_justnorm expects inputs with the same dtype");
  TORCH_CHECK(gate.scalar_type() == at::kFloat || gate.scalar_type() == at::kHalf ||
                  gate.scalar_type() == at::kBFloat16,
              "silu_mul_and_justnorm supports float32, float16 and bfloat16");
  TORCH_CHECK(rows_are_collapsible(gate) && rows_are_collapsible(up),
              "silu_mul_and_justnorm expects contiguous rows with unit inner stride");
  TORCH_CHECK(!at::GradMode::is_enabled() || (!gate.requires_grad() && !up.requires_grad()),
              "silu_mul_and_justnorm is inference-only");

  const c10::cuda::CUDAGuard guard(gate.device());
  auto out = at::empty(gate.sizes(), gate.options());
  if (gate.numel() == 0) {
    return out;
  }

  const int64_t hidden_dim = gate.size(-1);
  const int64_t rows = gate.numel() / hidden_dim;
  TORCH_CHECK(rows <= std::numeric_limits<int>::max(),
              "silu_mul_and_justnorm has too many rows for a CUDA launch");

  switch (gate.scalar_type()) {
    case at::kFloat:
      launch<float>(gate, up, out, rows, hidden_dim, row_stride(gate), row_stride(up));
      break;
    case at::kHalf:
      launch<__half>(gate, up, out, rows, hidden_dim, row_stride(gate), row_stride(up));
      break;
    case at::kBFloat16:
      launch<__nv_bfloat16>(gate, up, out, rows, hidden_dim, row_stride(gate), row_stride(up));
      break;
    default:
      TORCH_CHECK(false, "unsupported dtype");
  }
  return out;
}

}  // namespace vllm_rlt
