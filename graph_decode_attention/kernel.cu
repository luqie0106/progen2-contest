// Q=1, H=16, D=96 only. One CTA/head; no global score/probability tensor.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <hip/hip_runtime.h>
#include <cmath>

using at::Tensor;
constexpr int THREADS = 256;
constexpr int MAX_KV = 1024;

__device__ float reduce(float x, float* scratch, bool maximum) {
    const int t = threadIdx.x;
    scratch[t] = x;
    __syncthreads();
    for (int offset = THREADS/2; offset; offset /= 2) {
        if (t < offset)
            scratch[t] = maximum ? fmaxf(scratch[t], scratch[t+offset])
                                 : scratch[t] + scratch[t+offset];
        __syncthreads();
    }
    float result = scratch[0];
    // Readers must finish before another reduction reuses scratch.
    __syncthreads();
    return result;
}

__global__ void decode(const float* q, const float* k, const float* v,
                       const bool* visible, const int64_t* position, float* out,
                       int capacity, int64_t qs0, int64_t qs1,
                       int64_t ks0, int64_t ks1, int64_t ks2,
                       int64_t vs0, int64_t vs1, int64_t vs2, float operand_scale) {
    const int t = threadIdx.x, bh = blockIdx.x, b = bh/16, h = bh%16;
    const int64_t last = *position; // Device scalar changes during Graph replay.
    __shared__ float query[96];
    __shared__ float weights[MAX_KV];
    __shared__ float scratch[THREADS];
    if (t < 96) query[t] = q[b*qs0+h*qs1+t] * operand_scale;
    __syncthreads();
    float local_max = -INFINITY;
    for (int key=t; key<capacity; key+=THREADS) {
        float score = -INFINITY;
        if (key <= last && visible[key]) {
            score = 0.0f;
            // Deliberately serial FP32 FMA, unlike the old product/tree sum.
            // Both operands are rounded to FP32 after pre-scaling.
            for (int d=0; d<96; ++d) {
                const float kd = k[b*ks0+h*ks1+key*ks2+d] * operand_scale;
                score = fmaf(query[d], kd, score);
            }
        }
        weights[key] = score;
        local_max = fmaxf(local_max, score);
    }
    const float maximum = reduce(local_max, scratch, true);
    float local_sum = 0.0f;
    for (int key=t; key<capacity; key+=THREADS) {
        // expf, not __expf / fast-math. No online rescaling/merging.
        const float e = (key <= last && visible[key]) ? expf(weights[key]-maximum) : 0.0f;
        weights[key] = e;
        local_sum += e;
    }
    const float denominator = reduce(local_sum, scratch, false);
    for (int key=t; key<capacity; key+=THREADS) weights[key] /= denominator;
    __syncthreads();
    if (t < 96) {
        float value = 0.0f;
        for (int key=0; key<capacity; ++key) {
            // Do not load masked V: even 0*NaN would contaminate the output.
            if (key <= last && visible[key])
                value = fmaf(weights[key], v[b*vs0+h*vs1+key*vs2+t], value);
        }
        out[bh*96+t] = value;
    }
}

void forward(Tensor q, Tensor k, Tensor v, Tensor visible, Tensor position,
             Tensor out, double scale) {
    TORCH_CHECK(!at::GradMode::is_enabled(), "Inference mode required");
    for (const auto& x : {q,k,v,out}) {
        TORCH_CHECK(x.is_cuda() && x.device()==q.device() && x.scalar_type()==at::kFloat,
                    "Requires same-device FP32 tensors");
        TORCH_CHECK(x.dim()==4 && x.stride(3)==1, "Requires rank4 with contiguous D");
    }
    TORCH_CHECK((q.size(0)==1 || q.size(0)==4 || q.size(0)==8) && q.size(1)==16 &&
                q.size(2)==1 && q.size(3)==96, "Decode only: B1/4/8 H16 Q1 D96");
    TORCH_CHECK(k.sizes()==v.sizes() && k.size(0)==q.size(0) && k.size(1)==16 &&
                k.size(3)==96 && k.size(2)>0 && k.size(2)<=MAX_KV, "Invalid KV capacity");
    TORCH_CHECK(visible.is_cuda() && visible.device()==q.device() &&
                visible.scalar_type()==at::kBool && visible.dim()==1 &&
                visible.numel()==k.size(2) && visible.is_contiguous(), "Invalid mask");
    TORCH_CHECK(position.is_cuda() && position.device()==q.device() &&
                position.scalar_type()==at::kLong && position.dim()==0, "Invalid device position");
    TORCH_CHECK(out.sizes()==q.sizes() && out.is_contiguous(), "Output must be dense BH1D");
    for (const auto& x : {q,k,v})
        TORCH_CHECK(!out.is_alias_of(x), "Output must not alias inputs");
    TORCH_CHECK(std::isfinite(scale) && scale>0, "Invalid scale");
    const c10::cuda::CUDAGuard guard(q.device());
    // Host-only constant configuration. No device scalar extraction/synchronization.
    const float a = static_cast<float>(std::sqrt(scale));
    decode<<<q.size(0)*16, THREADS, 0, at::cuda::getCurrentCUDAStream(q.get_device())>>>(
        q.data_ptr<float>(),k.data_ptr<float>(),v.data_ptr<float>(),visible.data_ptr<bool>(),
        position.data_ptr<int64_t>(),out.data_ptr<float>(),k.size(2),q.stride(0),q.stride(1),
        k.stride(0),k.stride(1),k.stride(2),v.stride(0),v.stride(1),v.stride(2),a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
