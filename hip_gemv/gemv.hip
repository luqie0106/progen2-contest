// FP16-stored weight GEMV for small M: y[m, n] = sum_k x[m, k] * float(w[n, k]) (+ bias[n - bias_start]).
// FP32 activations, FP32 FMA accumulation per lane, fixed-order butterfly reduction, FP32 output.
// WAVES wavefronts per block, one output column per wavefront; each lane streams 16-byte FP16 vectors.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace {

constexpr int kWave = 64;

template <int M, int WAVES>
__global__ __launch_bounds__(kWave * WAVES)
void gemv_kernel(const float* __restrict__ x, int x_stride,
                 const __half* __restrict__ w, const float* __restrict__ bias,
                 float* __restrict__ y, int y_stride, int n_total, int k_total, int bias_start) {
  const int lane = threadIdx.x % kWave;
  const int n = blockIdx.x * WAVES + threadIdx.x / kWave;
  if (n >= n_total) return;
  const __half* row = w + static_cast<int64_t>(n) * k_total;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
  for (int k0 = lane * 8; k0 < k_total; k0 += kWave * 8) {
    const uint4 packed = __builtin_nontemporal_load(reinterpret_cast<const uint4*>(row + k0));
    const __half2* h2 = reinterpret_cast<const __half2*>(&packed);
    float wf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h2[i]);
      wf[2 * i] = f.x;
      wf[2 * i + 1] = f.y;
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float4 a = *reinterpret_cast<const float4*>(x + m * x_stride + k0);
      const float4 b = *reinterpret_cast<const float4*>(x + m * x_stride + k0 + 4);
      float s = acc[m];
      s = __fmaf_rn(a.x, wf[0], s);
      s = __fmaf_rn(a.y, wf[1], s);
      s = __fmaf_rn(a.z, wf[2], s);
      s = __fmaf_rn(a.w, wf[3], s);
      s = __fmaf_rn(b.x, wf[4], s);
      s = __fmaf_rn(b.y, wf[5], s);
      s = __fmaf_rn(b.z, wf[6], s);
      s = __fmaf_rn(b.w, wf[7], s);
      acc[m] = s;
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = acc[m];
#pragma unroll
    for (int offset = kWave / 2; offset > 0; offset >>= 1) v += __shfl_xor(v, offset, kWave);
    acc[m] = v;
  }
  if (lane == 0) {
    const float b = (bias != nullptr && n >= bias_start) ? bias[n - bias_start] : 0.f;
#pragma unroll
    for (int m = 0; m < M; ++m) y[m * y_stride + n] = acc[m] + b;
  }
}

template <int M, int WAVES>
void launch(const float* x, int xs, const __half* w, const float* bias, float* y, int ys,
            int n, int k, int bias_start, hipStream_t stream) {
  hipLaunchKernelGGL((gemv_kernel<M, WAVES>), dim3((n + WAVES - 1) / WAVES), dim3(kWave * WAVES), 0, stream,
                     x, xs, w, bias, y, ys, n, k, bias_start);
}

template <int M>
int dispatch(int waves, const float* x, int xs, const __half* w, const float* bias, float* y, int ys,
             int n, int k, int bias_start, hipStream_t s) {
  switch (waves) {
    case 1: launch<M, 1>(x, xs, w, bias, y, ys, n, k, bias_start, s); break;
    case 2: launch<M, 2>(x, xs, w, bias, y, ys, n, k, bias_start, s); break;
    case 4: launch<M, 4>(x, xs, w, bias, y, ys, n, k, bias_start, s); break;
    default: return -3;
  }
  return 0;
}

}  // namespace

// Returns 0 on success. Layout contract is validated by the Python caller; this rejects
// unsupported M/WAVES and K/alignment combinations without any fallback.
extern "C" int w16_gemv(int m, int waves, const float* x, int x_stride, const void* w, const float* bias,
                        float* y, int y_stride, int n, int k, int bias_start, void* stream) {
  if (!x || !w || !y || n <= 0 || k <= 0 || k % (kWave * 8) || x_stride % 4) return -1;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) % 16) return -2;
  const auto* wh = static_cast<const __half*>(w);
  auto s = static_cast<hipStream_t>(stream);
  int status;
  switch (m) {
    case 1: status = dispatch<1>(waves, x, x_stride, wh, bias, y, y_stride, n, k, bias_start, s); break;
    case 4: status = dispatch<4>(waves, x, x_stride, wh, bias, y, y_stride, n, k, bias_start, s); break;
    case 8: status = dispatch<8>(waves, x, x_stride, wh, bias, y, y_stride, n, k, bias_start, s); break;
    default: return -4;
  }
  if (status) return status;
  return static_cast<int>(hipGetLastError());
}
