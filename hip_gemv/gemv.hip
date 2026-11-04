// FP16-stored weight GEMV for small M: y[m, n] = sum_k x[m, k] * float(w[n, k]) (+ bias[n - bias_start]).
// FP32 activations, FP32 FMA accumulation per lane, fixed-order butterfly reduction, FP32 output.
// WAVES wavefronts per block, COLS output columns per wavefront; each lane streams 16-byte FP16 vectors.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace {

constexpr int kWave = 64;

template <int M, int WAVES, int COLS>
__global__ __launch_bounds__(kWave * WAVES)
void gemv_kernel(const float* __restrict__ x, int x_stride,
                 const __half* __restrict__ w, const float* __restrict__ bias,
                 float* __restrict__ y, int y_stride, int n_total, int k_total, int bias_start) {
  // Each wavefront owns COLS adjacent output columns; every activation vector loaded per K step
  // is reused across those COLS weight rows, so activation traffic is amortized COLS times.
  const int lane = threadIdx.x % kWave;
  const int n0 = (blockIdx.x * WAVES + threadIdx.x / kWave) * COLS;
  if (n0 >= n_total) return;
  float acc[M][COLS];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int c = 0; c < COLS; ++c) acc[m][c] = 0.f;
  for (int k0 = lane * 8; k0 < k_total; k0 += kWave * 8) {
    float wf[COLS][8];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const uint4 packed = *reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n0 + c) * k_total + k0);
      const __half2* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        wf[c][2 * i] = f.x;
        wf[c][2 * i + 1] = f.y;
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float4 a = *reinterpret_cast<const float4*>(x + m * x_stride + k0);
      const float4 b = *reinterpret_cast<const float4*>(x + m * x_stride + k0 + 4);
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        float s = acc[m][c];
        s = __fmaf_rn(a.x, wf[c][0], s);
        s = __fmaf_rn(a.y, wf[c][1], s);
        s = __fmaf_rn(a.z, wf[c][2], s);
        s = __fmaf_rn(a.w, wf[c][3], s);
        s = __fmaf_rn(b.x, wf[c][4], s);
        s = __fmaf_rn(b.y, wf[c][5], s);
        s = __fmaf_rn(b.z, wf[c][6], s);
        s = __fmaf_rn(b.w, wf[c][7], s);
        acc[m][c] = s;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      float v = acc[m][c];
#pragma unroll
      for (int offset = kWave / 2; offset > 0; offset >>= 1) v += __shfl_xor(v, offset, kWave);
      acc[m][c] = v;
    }
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const int n = n0 + c;
      const float b = (bias != nullptr && n >= bias_start) ? bias[n - bias_start] : 0.f;
#pragma unroll
      for (int m = 0; m < M; ++m) y[m * y_stride + n] = acc[m][c] + b;
    }
  }
}

template <int M, int WAVES, int COLS>
void launch(const float* x, int xs, const __half* w, const float* bias, float* y, int ys,
            int n, int k, int bias_start, hipStream_t stream) {
  const int per_block = WAVES * COLS;
  hipLaunchKernelGGL((gemv_kernel<M, WAVES, COLS>), dim3((n + per_block - 1) / per_block), dim3(kWave * WAVES),
                     0, stream, x, xs, w, bias, y, ys, n, k, bias_start);
}


// Packed variant: pairs of activation rows share one FP16 weight value; each pair uses an IEEE
// FMA on a 2-wide vector (v_pk_fma_f32 where available). Per-element arithmetic, operand order and
// lane reduction match gemv_kernel exactly, so outputs should be bitwise identical.
typedef float f2 __attribute__((ext_vector_type(2)));

__device__ inline f2 fma2(f2 a, f2 b, f2 c) {
#if __has_builtin(__builtin_elementwise_fma)
  return __builtin_elementwise_fma(a, b, c);
#else
  return f2{__fmaf_rn(a.x, b.x, c.x), __fmaf_rn(a.y, b.y, c.y)};
#endif
}

template <int M, int WAVES, int COLS>
__global__ __launch_bounds__(kWave * WAVES)
void gemv_packed(const float* __restrict__ x, int x_stride,
                 const __half* __restrict__ w, const float* __restrict__ bias,
                 float* __restrict__ y, int y_stride, int n_total, int k_total, int bias_start) {
  static_assert(M % 2 == 0, "packed rows");
  const int lane = threadIdx.x % kWave;
  const int n0 = (blockIdx.x * WAVES + threadIdx.x / kWave) * COLS;
  if (n0 >= n_total) return;
  f2 acc[M / 2][COLS];
#pragma unroll
  for (int p = 0; p < M / 2; ++p)
#pragma unroll
    for (int c = 0; c < COLS; ++c) acc[p][c] = f2{0.f, 0.f};
  for (int k0 = lane * 8; k0 < k_total; k0 += kWave * 8) {
    float wf[COLS][8];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const uint4 packed = *reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n0 + c) * k_total + k0);
      const __half2* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        wf[c][2 * i] = f.x;
        wf[c][2 * i + 1] = f.y;
      }
    }
#pragma unroll
    for (int p = 0; p < M / 2; ++p) {
      float a0[8], a1[8];
      *reinterpret_cast<float4*>(a0) = *reinterpret_cast<const float4*>(x + (2 * p) * x_stride + k0);
      *reinterpret_cast<float4*>(a0 + 4) = *reinterpret_cast<const float4*>(x + (2 * p) * x_stride + k0 + 4);
      *reinterpret_cast<float4*>(a1) = *reinterpret_cast<const float4*>(x + (2 * p + 1) * x_stride + k0);
      *reinterpret_cast<float4*>(a1 + 4) = *reinterpret_cast<const float4*>(x + (2 * p + 1) * x_stride + k0 + 4);
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        f2 s = acc[p][c];
#pragma unroll
        for (int i = 0; i < 8; ++i) s = fma2(f2{a0[i], a1[i]}, f2{wf[c][i], wf[c][i]}, s);
        acc[p][c] = s;
      }
    }
  }
#pragma unroll
  for (int p = 0; p < M / 2; ++p)
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      float v0 = acc[p][c].x, v1 = acc[p][c].y;
#pragma unroll
      for (int offset = kWave / 2; offset > 0; offset >>= 1) {
        v0 += __shfl_xor(v0, offset, kWave);
        v1 += __shfl_xor(v1, offset, kWave);
      }
      acc[p][c] = f2{v0, v1};
    }
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const int n = n0 + c;
      const float b = (bias != nullptr && n >= bias_start) ? bias[n - bias_start] : 0.f;
#pragma unroll
      for (int p = 0; p < M / 2; ++p) {
        y[(2 * p) * y_stride + n] = acc[p][c].x + b;
        y[(2 * p + 1) * y_stride + n] = acc[p][c].y + b;
      }
    }
  }
}

template <int M, int WAVES, int COLS>
void launch_packed(const float* x, int xs, const __half* w, const float* bias, float* y, int ys,
                   int n, int k, int bias_start, hipStream_t stream) {
  const int per_block = WAVES * COLS;
  hipLaunchKernelGGL((gemv_packed<M, WAVES, COLS>), dim3((n + per_block - 1) / per_block), dim3(kWave * WAVES),
                     0, stream, x, xs, w, bias, y, ys, n, k, bias_start);
}

// config = WAVES * 10 + COLS (e.g. 14 = one wave, four columns); +100 selects the packed kernel.
template <int M>
int dispatch(int config, const float* x, int xs, const __half* w, const float* bias, float* y, int ys,
             int n, int k, int bias_start, hipStream_t s) {
  if (n % (config % 10)) return -5;
  if constexpr (M % 2 == 0) {
    switch (config) {
      case 114: launch_packed<M, 1, 4>(x, xs, w, bias, y, ys, n, k, bias_start, s); return 0;
      case 124: launch_packed<M, 2, 4>(x, xs, w, bias, y, ys, n, k, bias_start, s); return 0;
      case 128: launch_packed<M, 2, 8>(x, xs, w, bias, y, ys, n, k, bias_start, s); return 0;
      case 144: launch_packed<M, 4, 4>(x, xs, w, bias, y, ys, n, k, bias_start, s); return 0;
      case 148: launch_packed<M, 4, 8>(x, xs, w, bias, y, ys, n, k, bias_start, s); return 0;
      default: break;
    }
  }
  switch (config) {
    case 11: launch<M, 1, 1>(x, xs, w, bias, y, ys, n, k, bias_start, s); break;
    case 14: launch<M, 1, 4>(x, xs, w, bias, y, ys, n, k, bias_start, s); break;
    case 18: launch<M, 1, 8>(x, xs, w, bias, y, ys, n, k, bias_start, s); break;
    case 24: launch<M, 2, 4>(x, xs, w, bias, y, ys, n, k, bias_start, s); break;
    case 28: launch<M, 2, 8>(x, xs, w, bias, y, ys, n, k, bias_start, s); break;
    case 44: launch<M, 4, 4>(x, xs, w, bias, y, ys, n, k, bias_start, s); break;
    case 48: launch<M, 4, 8>(x, xs, w, bias, y, ys, n, k, bias_start, s); break;
    default: return -3;
  }
  return 0;
}


// Split-K variant for larger M: grid (N / (WAVES*COLS), SPLITS). Each block stages its K slice of all
// M activation rows in LDS once; each wavefront owns COLS columns. Per-lane FP32 FMA over its strided
// K positions, fixed butterfly reduction, then partial[split][m][n] is written. A second kernel adds the
// SPLITS partials in index order plus bias. Accumulation order differs from the unsplit kernel.
template <int M, int WAVES, int COLS, int KSLICE>
__global__ __launch_bounds__(kWave * WAVES)
void gemv_splitk(const float* __restrict__ x, int x_stride, const __half* __restrict__ w,
                 float* __restrict__ partial, int n_total, int k_total) {
  __shared__ float xs[M][KSLICE];
  const int split = blockIdx.y;
  const int kbase = split * KSLICE;
  for (int i = threadIdx.x * 4; i < M * KSLICE; i += kWave * WAVES * 4) {
    const int m = i / KSLICE, kk = i % KSLICE;
    *reinterpret_cast<float4*>(&xs[m][kk]) = *reinterpret_cast<const float4*>(x + m * x_stride + kbase + kk);
  }
  __syncthreads();
  const int lane = threadIdx.x % kWave;
  const int n0 = (blockIdx.x * WAVES + threadIdx.x / kWave) * COLS;
  if (n0 >= n_total) return;
  float acc[M][COLS];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int c = 0; c < COLS; ++c) acc[m][c] = 0.f;
#pragma unroll
  for (int kk = lane * 8; kk < KSLICE; kk += kWave * 8) {
    float wf[COLS][8];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const uint4 packed = *reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n0 + c) * k_total + kbase + kk);
      const __half2* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        wf[c][2 * i] = f.x;
        wf[c][2 * i + 1] = f.y;
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float a[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) a[i] = xs[m][kk + i];
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        float t = acc[m][c];
#pragma unroll
        for (int i = 0; i < 8; ++i) t = __fmaf_rn(a[i], wf[c][i], t);
        acc[m][c] = t;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      float v = acc[m][c];
#pragma unroll
      for (int offset = kWave / 2; offset > 0; offset >>= 1) v += __shfl_xor(v, offset, kWave);
      acc[m][c] = v;
    }
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < COLS; ++c)
#pragma unroll
      for (int m = 0; m < M; ++m)
        partial[(static_cast<int64_t>(split) * M + m) * n_total + n0 + c] = acc[m][c];
  }
}

template <int M>
__global__ void splitk_finish(const float* __restrict__ partial, const float* __restrict__ bias,
                              float* __restrict__ y, int y_stride, int n_total, int splits, int bias_start) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * n_total) return;
  const int m = i / n_total, n = i % n_total;
  float v = partial[i];
  for (int s = 1; s < splits; ++s) v += partial[static_cast<int64_t>(s) * M * n_total + i];
  if (bias != nullptr && n >= bias_start) v += bias[n - bias_start];
  y[m * y_stride + n] = v;
}

template <int M, int WAVES, int COLS, int KSLICE>
int launch_splitk(const float* x, int xs, const __half* w, const float* bias, float* y, int ys,
                  int n, int k, int bias_start, float* partial, hipStream_t stream) {
  if (k % KSLICE || n % (WAVES * COLS)) return -6;
  const int splits = k / KSLICE;
  hipLaunchKernelGGL((gemv_splitk<M, WAVES, COLS, KSLICE>), dim3(n / (WAVES * COLS), splits), dim3(kWave * WAVES),
                     0, stream, x, xs, w, partial, n, k);
  hipLaunchKernelGGL((splitk_finish<M>), dim3((M * n + 255) / 256), dim3(256), 0, stream,
                     partial, bias, y, ys, n, splits, bias_start);
  return 0;
}

}  // namespace

// Split-K entry; partial must hold (k / kslice) * m * n floats. config = WAVES*10+COLS, kslice in {512,1536}.
extern "C" int w16_gemv_splitk(int m, int config, int kslice, const float* x, int x_stride, const void* w,
                               const float* bias, float* y, int y_stride, int n, int k, int bias_start,
                               float* partial, void* stream) {
  if (!x || !w || !y || !partial || x_stride % 4) return -1;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) % 16) return -2;
  const auto* wh = static_cast<const __half*>(w);
  auto s = static_cast<hipStream_t>(stream);
  int status = -3;
#define SK(MM, WV, CL, KS) if (m == MM && config == WV * 10 + CL && kslice == KS) \
    status = launch_splitk<MM, WV, CL, KS>(x, x_stride, wh, bias, y, y_stride, n, k, bias_start, partial, s);
  SK(8, 1, 4, 512) SK(8, 2, 4, 512) SK(8, 4, 4, 512) SK(8, 2, 8, 512) SK(8, 4, 8, 512)
  SK(8, 1, 4, 1536) SK(8, 2, 4, 1536) SK(8, 4, 4, 1536) SK(8, 2, 8, 1536)
  SK(4, 2, 4, 512) SK(4, 4, 4, 512)
#undef SK
  if (status) return status;
  return static_cast<int>(hipGetLastError());
}

namespace {

}  // namespace

// Returns 0 on success. Layout contract is validated by the Python caller; this rejects
// unsupported M/WAVES and K/alignment combinations without any fallback.
extern "C" int w16_gemv(int m, int config, const float* x, int x_stride, const void* w, const float* bias,
                        float* y, int y_stride, int n, int k, int bias_start, void* stream) {
  if (!x || !w || !y || n <= 0 || k <= 0 || k % (kWave * 8) || x_stride % 4) return -1;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) % 16) return -2;
  const auto* wh = static_cast<const __half*>(w);
  auto s = static_cast<hipStream_t>(stream);
  int status;
  switch (m) {
    case 1: status = dispatch<1>(config, x, x_stride, wh, bias, y, y_stride, n, k, bias_start, s); break;
    case 4: status = dispatch<4>(config, x, x_stride, wh, bias, y, y_stride, n, k, bias_start, s); break;
    case 8: status = dispatch<8>(config, x, x_stride, wh, bias, y, y_stride, n, k, bias_start, s); break;
    default: return -4;
  }
  if (status) return status;
  return static_cast<int>(hipGetLastError());
}

extern "C" int w16_gemv_packed_builtin() {
#if __has_builtin(__builtin_elementwise_fma)
  return 1;
#else
  return 0;
#endif
}
