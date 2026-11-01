// Isolated experiment: no model installation, atomics, packing, or epilogue.
#include <hip/hip_runtime.h>
#include <cmath>

template<int M, int Lanes, int Rows>
__global__ void project(const float* x, const float* w, float* y) {
    const int lane = threadIdx.x % Lanes;
    const int row = threadIdx.x / Lanes;
    const int n = blockIdx.x * Rows + row;
    float acc[M] = {};
    for (int k = lane; k < 1536; k += Lanes) {
        const float weight = w[n * 1536 + k];
        #pragma unroll
        for (int m = 0; m < M; ++m)
            acc[m] = fmaf(x[m * 1536 + k], weight, acc[m]);
    }
    __shared__ float partial[M][256];
    #pragma unroll
    for (int m = 0; m < M; ++m) partial[m][threadIdx.x] = acc[m];
    __syncthreads();
    for (int step = Lanes / 2; step; step /= 2) {
        if (lane < step) {
            #pragma unroll
            for (int m = 0; m < M; ++m)
                partial[m][threadIdx.x] += partial[m][threadIdx.x + step];
        }
        __syncthreads();
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) y[m * 1536 + n] = partial[m][threadIdx.x];
    }
}

template<int M>
void launch(int variant, const float* x, const float* w, float* y, hipStream_t stream) {
    if (variant == 0)
        hipLaunchKernelGGL((project<M,64,4>), dim3(384), dim3(256), 0, stream, x,w,y);
    else
        hipLaunchKernelGGL((project<M,256,1>), dim3(1536), dim3(256), 0, stream, x,w,y);
}

extern "C" int decode_project(int m, int variant, const float* x,
                              const float* w, float* y, void* stream) {
    if (variant < 0 || variant > 1 || !x || !w || !y) return -1;
    auto s = reinterpret_cast<hipStream_t>(stream);
    switch(m) {
        case 1: launch<1>(variant,x,w,y,s); break;
        case 4: launch<4>(variant,x,w,y,s); break;
        case 8: launch<8>(variant,x,w,y,s); break;
        default: return -2;
    }
    return int(hipGetLastError());
}
