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

// Column-per-lane variant on a pre-tiled weight layout. A tile is CW adjacent output columns; lane
// (kq * CW + c) owns column c of the tile and K sub-blocks kq, kq + NQ, ... (NQ = 64 / CW) of 8 values.
// Tiled layout per tile: [K / (8 * NQ)][NQ][CW][8] halves, so each wave load is 1 KiB contiguous.
// The block's KSPLIT wavefronts split K into equal contiguous ranges; each lane owns COLS tiles.
// Order per output: sequential FP32 FMA over the lane's K values, butterfly over the NQ kq-lanes,
// then wave partials summed in wave order in LDS, plus bias. For CW == 64 the activation address is
// wave-uniform (readfirstlane), so activations can be fetched through the scalar path.
// gelu_new exactly as mlp_fusion/triton_gelu.py: no contraction, ocml tanh (Triton libdevice.tanh).
__device__ inline float gelu_new(float x, float c) {
#pragma clang fp contract(off)
  const float cubic = __fmul_rn(__fmul_rn(x, x), x);
  const float inner = __fmul_rn(c, __fadd_rn(x, __fmul_rn(0.044715f, cubic)));
  return __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.0f, tanhf(inner)));
}

template <int M, int CW, int COLS, int KSPLIT, bool GELU = false>
__global__ __launch_bounds__(kWave * KSPLIT)
void gemv_tiled(const float* __restrict__ x, int x_stride, const __half* __restrict__ wt,
                const float* __restrict__ bias, float* __restrict__ y, int y_stride,
                int n_total, int k_total, int bias_start, float gelu_c) {
  constexpr int NQ = kWave / CW;
  __shared__ float red[KSPLIT][M][COLS * CW];
  const int lane = threadIdx.x % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
  const int kq = NQ == 1 ? 0 : lane / CW, c = lane % CW;
  const int steps = k_total / (8 * NQ * KSPLIT);
  const int kbo0 = wave * steps;
  const int tile0 = blockIdx.x * COLS;
  const __half* wp = wt + static_cast<int64_t>(tile0) * k_total * CW + (static_cast<int64_t>(kbo0) * kWave + lane) * 8;
  float acc[COLS][M];
#pragma unroll
  for (int t = 0; t < COLS; ++t)
#pragma unroll
    for (int m = 0; m < M; ++m) acc[t][m] = 0.f;
#pragma unroll 4
  for (int s = 0; s < steps; ++s) {
    float wf[COLS][8];
#pragma unroll
    for (int t = 0; t < COLS; ++t) {
      const uint4 packed = *reinterpret_cast<const uint4*>(
          wp + static_cast<int64_t>(t) * k_total * CW + static_cast<int64_t>(s) * kWave * 8);
      const __half2* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        wf[t][2 * i] = f.x;
        wf[t][2 * i + 1] = f.y;
      }
    }
    const int k = ((kbo0 + s) * NQ + kq) * 8;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float4 a = *reinterpret_cast<const float4*>(x + m * x_stride + k);
      const float4 b = *reinterpret_cast<const float4*>(x + m * x_stride + k + 4);
#pragma unroll
      for (int t = 0; t < COLS; ++t) {
        float v = acc[t][m];
        v = __fmaf_rn(a.x, wf[t][0], v);
        v = __fmaf_rn(a.y, wf[t][1], v);
        v = __fmaf_rn(a.z, wf[t][2], v);
        v = __fmaf_rn(a.w, wf[t][3], v);
        v = __fmaf_rn(b.x, wf[t][4], v);
        v = __fmaf_rn(b.y, wf[t][5], v);
        v = __fmaf_rn(b.z, wf[t][6], v);
        v = __fmaf_rn(b.w, wf[t][7], v);
        acc[t][m] = v;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < COLS; ++t)
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float v = acc[t][m];
#pragma unroll
      for (int offset = kWave / 2; offset >= CW; offset >>= 1) v += __shfl_xor(v, offset, kWave);
      if (kq == 0) red[wave][m][t * CW + c] = v;
    }
  __syncthreads();
  for (int i = threadIdx.x; i < M * COLS * CW; i += kWave * KSPLIT) {
    const int m = i / (COLS * CW), cc = i % (COLS * CW);
    float v = red[0][m][cc];
#pragma unroll
    for (int w = 1; w < KSPLIT; ++w) v += red[w][m][cc];
    const int n = tile0 * CW + cc;
    if (bias != nullptr && n >= bias_start) v += bias[n - bias_start];
    if constexpr (GELU) v = gelu_new(v, gelu_c);
    y[m * y_stride + n] = v;
  }
}

// Joined-Q projection with RoPE + static KV-cache stores in the epilogue (cw 64, cols 1).
// Columns of the 4608-wide Q block are [q | v | k] x 16 heads x 96. Same per-column GEMV order as
// gemv_tiled; the epilogue reproduces graph_dataflow_fusion._rope_cache bit for bit: rotary lanes
// r < ROT use x*cos + (+/-partner)*sin as two separately rounded products and one rounded add,
// the sign flip is an XOR of the IEEE sign bit, and v is stored unchanged. Pairs (r, r^1) lie in
// one 64-column tile because tiles start on even columns.
template <int M, int KSPLIT>
__global__ __launch_bounds__(kWave * KSPLIT)
void gemv_q_rope(const float* __restrict__ x, int x_stride, const __half* __restrict__ wt,
                 int k_total, const float* __restrict__ sin_t, const float* __restrict__ cos_t,
                 int rot, const long* __restrict__ position_ptr, float* __restrict__ q_out, int q_stride,
                 float* __restrict__ cache_k, float* __restrict__ cache_v, int cache_b, int cache_h,
                 int cache_s, int mode) {
#pragma clang fp contract(off)
  constexpr int CW = 64, HEADS = 16, HW = 96, WIDTH = HEADS * HW;
  __shared__ float red[KSPLIT][M][CW];
  __shared__ float tile_v[M][CW];
  const int lane = threadIdx.x % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
  const int steps = k_total / (8 * KSPLIT);
  const int kbo0 = wave * steps;
  const int tile0 = blockIdx.x;
  const __half* wp = wt + static_cast<int64_t>(tile0) * k_total * CW + (static_cast<int64_t>(kbo0) * kWave + lane) * 8;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
#pragma unroll 4
  for (int s = 0; s < steps; ++s) {
    float wf[8];
    const uint4 packed = *reinterpret_cast<const uint4*>(wp + static_cast<int64_t>(s) * kWave * 8);
    const __half2* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h2[i]);
      wf[2 * i] = f.x;
      wf[2 * i + 1] = f.y;
    }
    const int k = (kbo0 + s) * 8;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float4 a = *reinterpret_cast<const float4*>(x + m * x_stride + k);
      const float4 b = *reinterpret_cast<const float4*>(x + m * x_stride + k + 4);
      float v = acc[m];
      v = __fmaf_rn(a.x, wf[0], v);
      v = __fmaf_rn(a.y, wf[1], v);
      v = __fmaf_rn(a.z, wf[2], v);
      v = __fmaf_rn(a.w, wf[3], v);
      v = __fmaf_rn(b.x, wf[4], v);
      v = __fmaf_rn(b.y, wf[5], v);
      v = __fmaf_rn(b.z, wf[6], v);
      v = __fmaf_rn(b.w, wf[7], v);
      acc[m] = v;
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) red[wave][m][lane] = acc[m];
  __syncthreads();
  for (int i = threadIdx.x; i < M * CW; i += kWave * KSPLIT) {
    const int m = i / CW, cc = i % CW;
    float v = red[0][m][cc];
#pragma unroll
    for (int w = 1; w < KSPLIT; ++w) v += red[w][m][cc];
    tile_v[m][cc] = v;
  }
  __syncthreads();
  const long position = *position_ptr;
  for (int i = threadIdx.x; i < M * CW; i += kWave * KSPLIT) {
    const int m = i / CW, cc = i % CW;
    const int n = tile0 * CW + cc;
    const int part = n / WIDTH, within = n % WIDTH;   // part 0 = q, 1 = v, 2 = k
    const int head = within / HW, r = within % HW;
    const float value = tile_v[m][cc];
    float result = value;
    if (part != 1 && r < rot) {
      const float partner = tile_v[m][cc ^ 1];
      const unsigned sign = (r & 1) == 0 ? 0x80000000u : 0u;
      const float rotated = __uint_as_float(__float_as_uint(partner) ^ sign);
      const float c = cos_t[position * rot + r], sn = sin_t[position * rot + r];
      const float x_cos = __fmul_rn(value, c), rotated_sin = __fmul_rn(rotated, sn);
      // mode 0: two rounded products + rounded add; 1/2: one product contracted into an FMA.
      result = mode == 1 ? __fmaf_rn(value, c, rotated_sin)
             : mode == 2 ? __fmaf_rn(rotated, sn, x_cos) : __fadd_rn(x_cos, rotated_sin);
    }
    if (part == 0) {
      q_out[static_cast<int64_t>(m) * q_stride + head * HW + r] = result;
    } else {
      const int64_t dst = static_cast<int64_t>(m) * cache_b + static_cast<int64_t>(head) * cache_h
                          + position * cache_s + r;
      (part == 2 ? cache_k : cache_v)[dst] = result;
    }
  }
}

template <int M, int CW, int COLS, int KSPLIT, bool GELU = false>
int launch_tiled(const float* x, int xs, const __half* w, const float* bias, float* y, int ys,
                 int n, int k, int bias_start, hipStream_t stream, float gelu_c = 0.f) {
  if (n % (CW * COLS) || k % (8 * (kWave / CW) * KSPLIT)) return -6;
  hipLaunchKernelGGL((gemv_tiled<M, CW, COLS, KSPLIT, GELU>), dim3(n / (CW * COLS)), dim3(kWave * KSPLIT),
                     0, stream, x, xs, w, bias, y, ys, n, k, bias_start, gelu_c);
  return 0;
}

// Cross-block K split of gemv_tiled (COLS = 1): grid (tiles, BSPLIT). Block bs covers K sub-blocks
// [bs * KSPLIT * steps, (bs + 1) * KSPLIT * steps); inside it waves split as in gemv_tiled. Each block
// writes its wave-ordered sum to a static partial buffer; the last-arriving block per tile (atomic
// counter) adds the BSPLIT partials in index order plus bias and resets the counter. Same-stream
// launches serialize, so the static buffers are reused safely; no host allocation, Graph-safe.
constexpr int kMaxTiles = 4096;
constexpr int kMaxPartial = 1 << 20;
__device__ unsigned int g_tile_counter[kMaxTiles];
__device__ float g_tile_partial[kMaxPartial];

template <int M, int CW, int KSPLIT, int BSPLIT>
__global__ __launch_bounds__(kWave * KSPLIT)
void gemv_tiled_bk(const float* __restrict__ x, int x_stride, const __half* __restrict__ wt,
                   const float* __restrict__ bias, float* __restrict__ y, int y_stride,
                   int n_total, int k_total, int bias_start) {
  constexpr int NQ = kWave / CW;
  __shared__ float red[KSPLIT][M][CW];
  __shared__ int is_last;
  const int lane = threadIdx.x % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
  const int kq = NQ == 1 ? 0 : lane / CW, c = lane % CW;
  const int bs = blockIdx.y, tile = blockIdx.x;
  const int steps = k_total / (8 * NQ * KSPLIT * BSPLIT);
  const int kbo0 = (bs * KSPLIT + wave) * steps;
  const __half* wp = wt + static_cast<int64_t>(tile) * k_total * CW + (static_cast<int64_t>(kbo0) * kWave + lane) * 8;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
#pragma unroll 4
  for (int s = 0; s < steps; ++s) {
    float wf[8];
    const uint4 packed = *reinterpret_cast<const uint4*>(wp + static_cast<int64_t>(s) * kWave * 8);
    const __half2* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h2[i]);
      wf[2 * i] = f.x;
      wf[2 * i + 1] = f.y;
    }
    const int k = ((kbo0 + s) * NQ + kq) * 8;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float4 a = *reinterpret_cast<const float4*>(x + m * x_stride + k);
      const float4 b = *reinterpret_cast<const float4*>(x + m * x_stride + k + 4);
      float v = acc[m];
      v = __fmaf_rn(a.x, wf[0], v);
      v = __fmaf_rn(a.y, wf[1], v);
      v = __fmaf_rn(a.z, wf[2], v);
      v = __fmaf_rn(a.w, wf[3], v);
      v = __fmaf_rn(b.x, wf[4], v);
      v = __fmaf_rn(b.y, wf[5], v);
      v = __fmaf_rn(b.z, wf[6], v);
      v = __fmaf_rn(b.w, wf[7], v);
      acc[m] = v;
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = acc[m];
#pragma unroll
    for (int offset = kWave / 2; offset >= CW; offset >>= 1) v += __shfl_xor(v, offset, kWave);
    if (kq == 0) red[wave][m][c] = v;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < M * CW; i += kWave * KSPLIT) {
    const int m = i / CW, cc = i % CW;
    float v = red[0][m][cc];
#pragma unroll
    for (int w = 1; w < KSPLIT; ++w) v += red[w][m][cc];
    g_tile_partial[(static_cast<int64_t>(bs) * M + m) * n_total + tile * CW + cc] = v;
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) is_last = atomicAdd(&g_tile_counter[tile], 1u) == BSPLIT - 1;
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  const volatile float* part = g_tile_partial;
  for (int i = threadIdx.x; i < M * CW; i += kWave * KSPLIT) {
    const int m = i / CW, n = tile * CW + i % CW;
    float v = part[static_cast<int64_t>(m) * n_total + n];
#pragma unroll
    for (int b = 1; b < BSPLIT; ++b) v += part[(static_cast<int64_t>(b) * M + m) * n_total + n];
    if (bias != nullptr && n >= bias_start) v += bias[n - bias_start];
    y[m * y_stride + n] = v;
  }
  if (threadIdx.x == 0) g_tile_counter[tile] = 0u;
}

template <int M, int CW, int KSPLIT, int BSPLIT>
int launch_tiled_bk(const float* x, int xs, const __half* w, const float* bias, float* y, int ys,
                    int n, int k, int bias_start, hipStream_t stream) {
  if (n % CW || k % (8 * (kWave / CW) * KSPLIT * BSPLIT) || n / CW > kMaxTiles
      || static_cast<int64_t>(BSPLIT) * M * n > kMaxPartial) return -6;
  hipLaunchKernelGGL((gemv_tiled_bk<M, CW, KSPLIT, BSPLIT>), dim3(n / CW, BSPLIT), dim3(kWave * KSPLIT),
                     0, stream, x, xs, w, bias, y, ys, n, k, bias_start);
  return 0;
}

// Two-segment variant of gemv_tiled_bk (out_proj + fc_out in one launch): y = [x1 | x2] @ [W1 | W2].T + bias,
// with W1 [N, K1] and W2 [N, K2] each tiled as for gemv_tiled (cw 64) and kept in their own buffers.
// K sub-block kb < K1 / 8 reads x1/W1, otherwise x2/W2; the sub-block index is wave-uniform, so the
// segment select is a uniform branch. Same per-lane FMA order, wave sum and BSPLIT combine as
// gemv_tiled_bk over the concatenated K. Uses the same static partial/counter buffers.
template <int M, int KSPLIT, int BSPLIT>
__global__ __launch_bounds__(kWave * KSPLIT)
void gemv_tiled_bk2(const float* __restrict__ x1, int x1_stride, const __half* __restrict__ w1, int k1,
                    const float* __restrict__ x2, int x2_stride, const __half* __restrict__ w2, int k2,
                    const float* __restrict__ bias, float* __restrict__ y, int y_stride, int n_total) {
  constexpr int CW = 64;
  __shared__ float red[KSPLIT][M][CW];
  __shared__ int is_last;
  const int lane = threadIdx.x % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
  const int bs = blockIdx.y, tile = blockIdx.x;
  const int b1 = k1 / 8;
  const int steps = (k1 + k2) / (8 * KSPLIT * BSPLIT);
  const int kbo0 = (bs * KSPLIT + wave) * steps;
  const __half* t1 = w1 + static_cast<int64_t>(tile) * k1 * CW + lane * 8;
  const __half* t2 = w2 + static_cast<int64_t>(tile) * k2 * CW + lane * 8;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
#pragma unroll 4
  for (int s = 0; s < steps; ++s) {
    const int kb = kbo0 + s;
    const bool first = kb < b1;
    const __half* wp = first ? t1 + static_cast<int64_t>(kb) * kWave * 8 : t2 + static_cast<int64_t>(kb - b1) * kWave * 8;
    const float* xp = first ? x1 + kb * 8 : x2 + (kb - b1) * 8;
    const int xs = first ? x1_stride : x2_stride;
    float wf[8];
    const uint4 packed = *reinterpret_cast<const uint4*>(wp);
    const __half2* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h2[i]);
      wf[2 * i] = f.x;
      wf[2 * i + 1] = f.y;
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float4 a = *reinterpret_cast<const float4*>(xp + m * xs);
      const float4 b = *reinterpret_cast<const float4*>(xp + m * xs + 4);
      float v = acc[m];
      v = __fmaf_rn(a.x, wf[0], v);
      v = __fmaf_rn(a.y, wf[1], v);
      v = __fmaf_rn(a.z, wf[2], v);
      v = __fmaf_rn(a.w, wf[3], v);
      v = __fmaf_rn(b.x, wf[4], v);
      v = __fmaf_rn(b.y, wf[5], v);
      v = __fmaf_rn(b.z, wf[6], v);
      v = __fmaf_rn(b.w, wf[7], v);
      acc[m] = v;
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) red[wave][m][lane] = acc[m];
  __syncthreads();
  for (int i = threadIdx.x; i < M * CW; i += kWave * KSPLIT) {
    const int m = i / CW, cc = i % CW;
    float v = red[0][m][cc];
#pragma unroll
    for (int w = 1; w < KSPLIT; ++w) v += red[w][m][cc];
    g_tile_partial[(static_cast<int64_t>(bs) * M + m) * n_total + tile * CW + cc] = v;
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) is_last = atomicAdd(&g_tile_counter[tile], 1u) == BSPLIT - 1;
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  const volatile float* part = g_tile_partial;
  for (int i = threadIdx.x; i < M * CW; i += kWave * KSPLIT) {
    const int m = i / CW, n = tile * CW + i % CW;
    float v = part[static_cast<int64_t>(m) * n_total + n];
#pragma unroll
    for (int b = 1; b < BSPLIT; ++b) v += part[(static_cast<int64_t>(b) * M + m) * n_total + n];
    if (bias != nullptr) v += bias[n];
    y[m * y_stride + n] = v;
  }
  if (threadIdx.x == 0) g_tile_counter[tile] = 0u;
}

// Joined projection in one launch: blocks [0, 72) are the 4608-wide Q block (plain tiled GEMV, or with
// ROPE the gemv_q_rope epilogue), blocks [72, 168) the 6144-wide MLP block with bias + gelu_new. Each
// block runs exactly the per-tile code of gemv_tiled<M, 64, 1, KSPLIT> / gemv_q_rope<M, KSPLIT>, so the
// outputs are expected bitwise equal to the two accepted launches; only the launch count changes.
template <int M, int KSPLIT, bool ROPE>
__global__ __launch_bounds__(kWave * KSPLIT)
void gemv_joined(const float* __restrict__ x, int x_stride, const __half* __restrict__ wq,
                 const __half* __restrict__ wm, int k_total, const float* __restrict__ bias, float gelu_c,
                 float* __restrict__ yq, int yq_stride, float* __restrict__ ym, int ym_stride,
                 const float* __restrict__ sin_t, const float* __restrict__ cos_t, int rot,
                 const long* __restrict__ position_ptr, float* __restrict__ cache_k, float* __restrict__ cache_v,
                 int cache_b, int cache_h, int cache_s, int mode) {
#pragma clang fp contract(off)
  constexpr int CW = 64, Q_TILES = 4608 / CW, HEADS = 16, HW = 96, WIDTH = HEADS * HW;
  __shared__ float red[KSPLIT][M][CW];
  __shared__ float tile_v[M][CW];
  const int lane = threadIdx.x % kWave;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
  const bool is_q = blockIdx.x < Q_TILES;
  const int tile0 = is_q ? blockIdx.x : blockIdx.x - Q_TILES;
  const int steps = k_total / (8 * KSPLIT);
  const int kbo0 = wave * steps;
  const __half* wp = (is_q ? wq : wm) + static_cast<int64_t>(tile0) * k_total * CW
                     + (static_cast<int64_t>(kbo0) * kWave + lane) * 8;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;
#pragma unroll 4
  for (int s = 0; s < steps; ++s) {
    float wf[8];
    const uint4 packed = *reinterpret_cast<const uint4*>(wp + static_cast<int64_t>(s) * kWave * 8);
    const __half2* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h2[i]);
      wf[2 * i] = f.x;
      wf[2 * i + 1] = f.y;
    }
    const int k = (kbo0 + s) * 8;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float4 a = *reinterpret_cast<const float4*>(x + m * x_stride + k);
      const float4 b = *reinterpret_cast<const float4*>(x + m * x_stride + k + 4);
      float v = acc[m];
      v = __fmaf_rn(a.x, wf[0], v);
      v = __fmaf_rn(a.y, wf[1], v);
      v = __fmaf_rn(a.z, wf[2], v);
      v = __fmaf_rn(a.w, wf[3], v);
      v = __fmaf_rn(b.x, wf[4], v);
      v = __fmaf_rn(b.y, wf[5], v);
      v = __fmaf_rn(b.z, wf[6], v);
      v = __fmaf_rn(b.w, wf[7], v);
      acc[m] = v;
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) red[wave][m][lane] = acc[m];
  __syncthreads();
  if (!is_q || !ROPE) {
    for (int i = threadIdx.x; i < M * CW; i += kWave * KSPLIT) {
      const int m = i / CW, cc = i % CW;
      float v = red[0][m][cc];
#pragma unroll
      for (int w = 1; w < KSPLIT; ++w) v += red[w][m][cc];
      const int n = tile0 * CW + cc;
      if (is_q) {
        yq[m * yq_stride + n] = v;
      } else {
        v += bias[n];
        ym[m * ym_stride + n] = gelu_new(v, gelu_c);
      }
    }
    return;
  }
  for (int i = threadIdx.x; i < M * CW; i += kWave * KSPLIT) {
    const int m = i / CW, cc = i % CW;
    float v = red[0][m][cc];
#pragma unroll
    for (int w = 1; w < KSPLIT; ++w) v += red[w][m][cc];
    tile_v[m][cc] = v;
  }
  __syncthreads();
  const long position = *position_ptr;
  for (int i = threadIdx.x; i < M * CW; i += kWave * KSPLIT) {
    const int m = i / CW, cc = i % CW;
    const int n = tile0 * CW + cc;
    const int part = n / WIDTH, within = n % WIDTH;   // part 0 = q, 1 = v, 2 = k
    const int head = within / HW, r = within % HW;
    const float value = tile_v[m][cc];
    float result = value;
    if (part != 1 && r < rot) {
      const float partner = tile_v[m][cc ^ 1];
      const unsigned sign = (r & 1) == 0 ? 0x80000000u : 0u;
      const float rotated = __uint_as_float(__float_as_uint(partner) ^ sign);
      const float c = cos_t[position * rot + r], sn = sin_t[position * rot + r];
      const float x_cos = __fmul_rn(value, c), rotated_sin = __fmul_rn(rotated, sn);
      // Identical to gemv_q_rope: the runtime mode select keeps the two products separately rounded.
      result = mode == 1 ? __fmaf_rn(value, c, rotated_sin)
             : mode == 2 ? __fmaf_rn(rotated, sn, x_cos) : __fadd_rn(x_cos, rotated_sin);
    }
    if (part == 0) {
      yq[static_cast<int64_t>(m) * yq_stride + head * HW + r] = result;
    } else {
      const int64_t dst = static_cast<int64_t>(m) * cache_b + static_cast<int64_t>(head) * cache_h
                          + position * cache_s + r;
      (part == 2 ? cache_k : cache_v)[dst] = result;
    }
  }
}

}  // namespace

// One-launch Joined entry (cw 64, cols 1): Q block to yq (with RoPE + KV stores when rope != 0) and
// MLP block with bias + gelu_new to ym. Rope arguments are ignored when rope == 0.
extern "C" int w16_gemv_joined(int m, int ksplit, int rope, const float* x, int x_stride, const void* wq,
                               const void* wm, int k, const float* bias, float gelu_c, float* yq, int yq_stride,
                               float* ym, int ym_stride, const float* sin_t, const float* cos_t, int rot,
                               const long* position, float* cache_k, float* cache_v, int cache_b, int cache_h,
                               int cache_s, void* stream) {
  if (!x || !wq || !wm || !yq || !ym || !bias || x_stride % 4 || k % (8 * ksplit)) return -1;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wq) | reinterpret_cast<uintptr_t>(wm)) % 16) return -2;
  if (rope && (!sin_t || !cos_t || !position || !cache_k || !cache_v || rot % 2 || rot > 96)) return -1;
  auto s = static_cast<hipStream_t>(stream);
  const auto* hq = static_cast<const __half*>(wq);
  const auto* hm = static_cast<const __half*>(wm);
  const dim3 grid((4608 + 6144) / 64);
#define JN(MM, KS, RP) if (m == MM && ksplit == KS && (rope != 0) == RP) { \
    hipLaunchKernelGGL((gemv_joined<MM, KS, RP>), grid, dim3(kWave * KS), 0, s, x, x_stride, hq, hm, k, bias, \
                       gelu_c, yq, yq_stride, ym, ym_stride, sin_t, cos_t, rot, position, cache_k, cache_v, \
                       cache_b, cache_h, cache_s, 0); \
    return static_cast<int>(hipGetLastError()); }
  JN(4, 8, false) JN(4, 8, true) JN(8, 8, true) JN(8, 8, false)
#undef JN
  return -3;
}

// Two-segment cross-block split entry (cw 64); W1/W2 tiled by tile_weight(W, 64).
extern "C" int w16_gemv_tiled_bk2(int m, int ksplit, int bsplit, const float* x1, int x1_stride, const void* w1,
                                  int k1, const float* x2, int x2_stride, const void* w2, int k2,
                                  const float* bias, float* y, int y_stride, int n, void* stream) {
  if (!x1 || !x2 || !w1 || !w2 || !y || x1_stride % 4 || x2_stride % 4 || k1 % 8 || k2 % 8) return -1;
  if ((reinterpret_cast<uintptr_t>(x1) | reinterpret_cast<uintptr_t>(x2) | reinterpret_cast<uintptr_t>(w1)
       | reinterpret_cast<uintptr_t>(w2)) % 16) return -2;
  if (n % 64 || n / 64 > kMaxTiles || (k1 + k2) % (8 * ksplit * bsplit)
      || static_cast<int64_t>(bsplit) * m * n > kMaxPartial) return -6;
  auto s = static_cast<hipStream_t>(stream);
  const auto* h1 = static_cast<const __half*>(w1);
  const auto* h2 = static_cast<const __half*>(w2);
#define BK2(MM, KS, BS) if (m == MM && ksplit == KS && bsplit == BS) { \
    hipLaunchKernelGGL((gemv_tiled_bk2<MM, KS, BS>), dim3(n / 64, BS), dim3(kWave * KS), 0, s, \
                       x1, x1_stride, h1, k1, x2, x2_stride, h2, k2, bias, y, y_stride, n); \
    return static_cast<int>(hipGetLastError()); }
  BK2(8, 8, 4) BK2(8, 8, 8) BK2(8, 8, 10) BK2(8, 8, 12) BK2(8, 8, 15) BK2(8, 16, 4) BK2(8, 16, 6)
  BK2(4, 8, 4) BK2(4, 8, 8) BK2(4, 8, 10) BK2(4, 16, 2) BK2(4, 16, 4) BK2(4, 16, 6)
#undef BK2
  return -3;
}

// Cross-block split entry; same tiled weight layout as w16_gemv_tiled (cols = 1).
extern "C" int w16_gemv_tiled_bk(int m, int cw, int ksplit, int bsplit, const float* x, int x_stride,
                                 const void* w, const float* bias, float* y, int y_stride, int n, int k,
                                 int bias_start, void* stream) {
  if (!x || !w || !y || x_stride % 4) return -1;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) % 16) return -2;
  const auto* wh = static_cast<const __half*>(w);
  auto s = static_cast<hipStream_t>(stream);
  int status = -3;
#define BK(MM, KS, BS) if (m == MM && cw == 64 && ksplit == KS && bsplit == BS) \
    status = launch_tiled_bk<MM, 64, KS, BS>(x, x_stride, wh, bias, y, y_stride, n, k, bias_start, s);
  BK(8, 8, 2) BK(8, 8, 4) BK(8, 8, 8) BK(8, 16, 2) BK(8, 16, 4) BK(8, 16, 8)
  BK(4, 8, 2) BK(4, 8, 4) BK(4, 8, 8) BK(4, 16, 2) BK(4, 16, 4) BK(4, 16, 8)
  BK(17, 4, 2) BK(17, 4, 4) BK(17, 4, 8) BK(17, 8, 2) BK(17, 8, 4)
#undef BK
  if (status) return status;
  return static_cast<int>(hipGetLastError());
}

// Tiled entry with gelu_new applied after bias (fc_in epilogue); cw = 64, cols = 1 only.
extern "C" int w16_gemv_tiled_gelu(int m, int ksplit, const float* x, int x_stride, const void* w,
                                   const float* bias, float* y, int y_stride, int n, int k, float gelu_c,
                                   void* stream) {
  if (!x || !w || !y || !bias || x_stride % 4) return -1;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) % 16) return -2;
  const auto* wh = static_cast<const __half*>(w);
  auto s = static_cast<hipStream_t>(stream);
  int status = -3;
  if (m == 4 && ksplit == 4) status = launch_tiled<4, 64, 1, 4, true>(x, x_stride, wh, bias, y, y_stride, n, k, 0, s, gelu_c);
  if (m == 4 && ksplit == 8) status = launch_tiled<4, 64, 1, 8, true>(x, x_stride, wh, bias, y, y_stride, n, k, 0, s, gelu_c);
  if (m == 8 && ksplit == 8) status = launch_tiled<8, 64, 1, 8, true>(x, x_stride, wh, bias, y, y_stride, n, k, 0, s, gelu_c);
  if (status) return status;
  return static_cast<int>(hipGetLastError());
}

// Joined-Q + RoPE + KV-cache store entry. sin/cos are contiguous [max_len, rot]; caches have unit
// stride on the head width; q_out is contiguous [m, 1, 16, 96].
extern "C" int w16_gemv_q_rope(int m, int ksplit, const float* x, int x_stride, const void* w, int k,
                               const float* sin_t, const float* cos_t, int rot, const long* position,
                               float* q_out, int q_stride, float* cache_k, float* cache_v, int cache_b, int cache_h,
                               int cache_s, int mode, void* stream) {
  if (!x || !w || !q_out || !cache_k || !cache_v || x_stride % 4 || rot % 2 || rot > 96) return -1;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) % 16) return -2;
  if (k % (8 * ksplit)) return -6;
  const auto* wh = static_cast<const __half*>(w);
  auto s = static_cast<hipStream_t>(stream);
  const dim3 grid(4608 / 64), block(kWave * ksplit);
#define QR(MM, KS) if (m == MM && ksplit == KS) { \
    hipLaunchKernelGGL((gemv_q_rope<MM, KS>), grid, block, 0, s, x, x_stride, wh, k, sin_t, cos_t, rot, \
                       position, q_out, q_stride, cache_k, cache_v, cache_b, cache_h, cache_s, mode); \
    return static_cast<int>(hipGetLastError()); }
  QR(4, 4) QR(4, 8) QR(8, 8)
#undef QR
  return -3;
}

// Tiled entry; w must be in the layout described at gemv_tiled for the same cw.
extern "C" int w16_gemv_tiled(int m, int cw, int cols, int ksplit, const float* x, int x_stride, const void* w,
                              const float* bias, float* y, int y_stride, int n, int k, int bias_start,
                              void* stream) {
  if (!x || !w || !y || x_stride % 4) return -1;
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) % 16) return -2;
  const auto* wh = static_cast<const __half*>(w);
  auto s = static_cast<hipStream_t>(stream);
  int status = -3;
#define TL(MM, CWW, CL, KS) if (m == MM && cw == CWW && cols == CL && ksplit == KS) \
    status = launch_tiled<MM, CWW, CL, KS>(x, x_stride, wh, bias, y, y_stride, n, k, bias_start, s);
#define TL_M(MM, CWW) TL(MM, CWW, 1, 4) TL(MM, CWW, 1, 8) TL(MM, CWW, 1, 16) TL(MM, CWW, 2, 4) TL(MM, CWW, 2, 8)
  TL_M(8, 64) TL_M(8, 32) TL_M(8, 16) TL_M(8, 8) TL_M(4, 64) TL_M(4, 32) TL_M(4, 16) TL_M(4, 8)
  TL(17, 64, 1, 4) TL(17, 64, 1, 8)
#undef TL_M
#undef TL
  if (status) return status;
  return static_cast<int>(hipGetLastError());
}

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

// FP32 single-query decode attention over the static KV cache [B, H, cap, 96] (unit stride on d,
// stride 96 on t). Grid (B*H, SPLITS), 256 threads. Split s covers rows [s*rows, (s+1)*rows) clipped
// to the device-side length (position + 1). All K and V loads of the split are issued up front
// (K: 8 lanes per row, 3 float4 each; V: 24 float4 columns x 8 row groups), then logits -> LDS,
// block max, exp + sum, V accumulation. The last-arriving split per (b, h) (atomic counter, reset
// afterwards) combines the split partials in index order. Different summation order than the
// Triton split kernel; the full Token gate decides.
namespace {

constexpr int kAttnSlots = 4096;
__device__ unsigned int g_attn_counter[kAttnSlots];
__device__ float g_attn_m[kAttnSlots];
__device__ float g_attn_l[kAttnSlots];
__device__ float g_attn_acc[kAttnSlots * 96];

__device__ inline float wave_max(float v) {
#pragma unroll
  for (int o = 32; o >= 1; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
  return v;
}

__device__ inline float wave_sum(float v) {
#pragma unroll
  for (int o = 32; o >= 1; o >>= 1) v += __shfl_xor(v, o, 64);
  return v;
}

template <int ROWS>
__global__ __launch_bounds__(256)
void attn_decode(const float* __restrict__ q, int q_b, int q_h, const float* __restrict__ k,
                 const float* __restrict__ v, int kv_b, int kv_h, const long* __restrict__ position_ptr,
                 int rows, int splits, int heads, float scale, float* __restrict__ out, int o_b, int o_h) {
#pragma clang fp contract(off)
  constexpr int KIT = ROWS / 32, VIT = ROWS / 8;
  __shared__ float logits[ROWS];
  __shared__ float red[8][96];
  __shared__ float wred[4];
  __shared__ int is_last;
  const int bh = blockIdx.x, s = blockIdx.y;
  const int b = bh / heads, h = bh % heads;
  const int tid = threadIdx.x, lane = tid % 64, wave = tid / 64;
  const int length = static_cast<int>(*position_ptr) + 1;
  const int lo = s * rows;
  const int n = max(min(lo + rows, length) - lo, 0);
  const float* kb = k + static_cast<int64_t>(b) * kv_b + static_cast<int64_t>(h) * kv_h + static_cast<int64_t>(lo) * 96;
  const float* vb = v + static_cast<int64_t>(b) * kv_b + static_cast<int64_t>(h) * kv_h + static_cast<int64_t>(lo) * 96;
  const float* qb = q + static_cast<int64_t>(b) * q_b + static_cast<int64_t>(h) * q_h;
  const int sub = lane & 7, rg = lane >> 3;
  const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 kf[KIT][3];
#pragma unroll
  for (int it = 0; it < KIT; ++it) {
    const int row = it * 32 + wave * 8 + rg;
#pragma unroll
    for (int j = 0; j < 3; ++j)
      kf[it][j] = row < n ? *reinterpret_cast<const float4*>(kb + row * 96 + sub * 4 + 32 * j) : zero;
  }
  const bool vact = tid < 192;
  const int c = tid % 24, g = tid / 24;
  float4 vf[VIT];
#pragma unroll
  for (int it = 0; it < VIT; ++it) {
    const int row = it * 8 + g;
    vf[it] = vact && row < n ? *reinterpret_cast<const float4*>(vb + row * 96 + c * 4) : zero;
  }
  float4 qf[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) qf[j] = *reinterpret_cast<const float4*>(qb + sub * 4 + 32 * j);
#pragma unroll
  for (int it = 0; it < KIT; ++it) {
    float d = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      d = __fmaf_rn(kf[it][j].x, qf[j].x, d);
      d = __fmaf_rn(kf[it][j].y, qf[j].y, d);
      d = __fmaf_rn(kf[it][j].z, qf[j].z, d);
      d = __fmaf_rn(kf[it][j].w, qf[j].w, d);
    }
    d += __shfl_xor(d, 1, 64);
    d += __shfl_xor(d, 2, 64);
    d += __shfl_xor(d, 4, 64);
    const int row = it * 32 + wave * 8 + rg;
    if (sub == 0 && row < n) logits[row] = __fmul_rn(d, scale);
  }
  __syncthreads();
  float mx = -INFINITY;
  for (int i = tid; i < n; i += 256) mx = fmaxf(mx, logits[i]);
  mx = wave_max(mx);
  if (lane == 0) wred[wave] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(wred[0], wred[1]), fmaxf(wred[2], wred[3]));
  __syncthreads();
  float sum = 0.f;
  for (int i = tid; i < n; i += 256) {
    const float p = expf(__fsub_rn(logits[i], mx));
    logits[i] = p;
    sum += p;
  }
  sum = wave_sum(sum);
  if (lane == 0) wred[wave] = sum;
  __syncthreads();
  sum = ((wred[0] + wred[1]) + wred[2]) + wred[3];
  float4 acc = zero;
#pragma unroll
  for (int it = 0; it < VIT; ++it) {
    const int row = it * 8 + g;
    if (row < n) {
      const float p = logits[row];
      acc.x = __fmaf_rn(p, vf[it].x, acc.x);
      acc.y = __fmaf_rn(p, vf[it].y, acc.y);
      acc.z = __fmaf_rn(p, vf[it].z, acc.z);
      acc.w = __fmaf_rn(p, vf[it].w, acc.w);
    }
  }
  if (vact) {
    red[g][c * 4] = acc.x;
    red[g][c * 4 + 1] = acc.y;
    red[g][c * 4 + 2] = acc.z;
    red[g][c * 4 + 3] = acc.w;
  }
  __syncthreads();
  const int slot = bh * splits + s;
  if (tid < 96) {
    float a = red[0][tid];
#pragma unroll
    for (int gg = 1; gg < 8; ++gg) a += red[gg][tid];
    g_attn_acc[static_cast<int64_t>(slot) * 96 + tid] = a;
  }
  if (tid == 0) {
    g_attn_m[slot] = n > 0 ? mx : -INFINITY;
    g_attn_l[slot] = n > 0 ? sum : 0.f;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) is_last = atomicAdd(&g_attn_counter[bh], 1u) == static_cast<unsigned>(splits - 1);
  __syncthreads();
  if (!is_last) return;
  __threadfence();
  const volatile float* pm = g_attn_m;
  const volatile float* pl = g_attn_l;
  const volatile float* pa = g_attn_acc;
  if (tid < 96) {
    float top = -INFINITY;
    for (int i = 0; i < splits; ++i) top = fmaxf(top, pm[bh * splits + i]);
    float num = 0.f, den = 0.f;
    for (int i = 0; i < splits; ++i) {
      const float m = pm[bh * splits + i];
      const float w = m == -INFINITY ? 0.f : expf(__fsub_rn(m, top));
      num = __fmaf_rn(w, pa[static_cast<int64_t>(bh * splits + i) * 96 + tid], num);
      den = __fmaf_rn(w, pl[bh * splits + i], den);
    }
    out[static_cast<int64_t>(b) * o_b + static_cast<int64_t>(h) * o_h + tid] = __fdiv_rn(num, den);
  }
  if (tid == 0) g_attn_counter[bh] = 0u;
}

}  // namespace

extern "C" int w16_attn_decode(const float* q, int q_b, int q_h, const float* k, const float* v, int kv_b, int kv_h,
                               const long* position, int batch, int heads, int rows, int splits, float scale,
                               float* out, int o_b, int o_h, void* stream) {
  if (!q || !k || !v || !position || !out || q_b % 4 || q_h % 4 || kv_b % 4 || kv_h % 4) return -1;
  if ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v)) % 16) return -2;
  if (batch * heads > kAttnSlots || batch * heads * splits > kAttnSlots || rows <= 0) return -6;
  auto st = static_cast<hipStream_t>(stream);
  const dim3 grid(batch * heads, splits), block(256);
#define AD(R) if (rows <= R) { \
    hipLaunchKernelGGL((attn_decode<R>), grid, block, 0, st, q, q_b, q_h, k, v, kv_b, kv_h, position, rows, \
                       splits, heads, scale, out, o_b, o_h); \
    return static_cast<int>(hipGetLastError()); }
  AD(32) AD(64) AD(96) AD(128)
#undef AD
  return -3;
}
