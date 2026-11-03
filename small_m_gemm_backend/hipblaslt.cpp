#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hipblaslt/hipblaslt.h>
#include <memory>

static void check(hipblasStatus_t s, const char* where) {
  TORCH_CHECK(s == HIPBLAS_STATUS_SUCCESS, where, " hipBLASLt status ", int(s));
}

// W is row-major [N,K], x is row-major [M,K]. Column-major Lt views
// W as [K,N], x as [K,M], output as [N,M]. One heuristic, no search.
class Plan {
  hipblasLtHandle_t h_{};
  hipblasLtMatmulDesc_t op_{};
  hipblasLtMatrixLayout_t a_{}, b_{}, c_{};
  hipblasLtMatmulPreference_t pref_{};
  hipblasLtMatmulHeuristicResult_t chosen_{};
  torch::Tensor weight_, workspace_;
  int64_t m_, n_, k_;
 public:
  Plan(torch::Tensor w, int64_t m): weight_(w), m_(m), n_(w.size(0)), k_(w.size(1)) {
    TORCH_CHECK(w.is_cuda() && w.scalar_type()==torch::kFloat32 && w.is_contiguous(), "invalid weight");
    check(hipblasLtCreate(&h_), "create");
    check(hipblasLtMatmulDescCreate(&op_, HIPBLAS_COMPUTE_32F, HIP_R_32F), "desc");
    hipblasOperation_t trans=HIPBLAS_OP_T;
    check(hipblasLtMatmulDescSetAttribute(op_, HIPBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)), "transa");
    check(hipblasLtMatrixLayoutCreate(&a_, HIP_R_32F, k_, n_, k_), "layout A");
    check(hipblasLtMatrixLayoutCreate(&b_, HIP_R_32F, k_, m_, k_), "layout B");
    check(hipblasLtMatrixLayoutCreate(&c_, HIP_R_32F, n_, m_, n_), "layout C");
    check(hipblasLtMatmulPreferenceCreate(&pref_), "preference");
    size_t bytes = 32 * 1024 * 1024;
    check(hipblasLtMatmulPreferenceSetAttribute(pref_, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)), "workspace preference");
    workspace_=torch::empty({static_cast<int64_t>(bytes)}, w.options().dtype(torch::kUInt8));
    int returned=0;
    check(hipblasLtMatmulAlgoGetHeuristic(h_, op_, a_, b_, c_, c_, pref_, 1, &chosen_, &returned), "heuristic");
    TORCH_CHECK(returned == 1 && chosen_.state == HIPBLAS_STATUS_SUCCESS, "no usable hipBLASLt heuristic");
    TORCH_CHECK(chosen_.workspaceSize <= bytes, "heuristic workspace exceeds allocation");
  }
  ~Plan() {
    if (pref_) hipblasLtMatmulPreferenceDestroy(pref_);
    if (a_) hipblasLtMatrixLayoutDestroy(a_);
    if (b_) hipblasLtMatrixLayoutDestroy(b_);
    if (c_) hipblasLtMatrixLayoutDestroy(c_);
    if (op_) hipblasLtMatmulDescDestroy(op_);
    if (h_) hipblasLtDestroy(h_);
  }
  torch::Tensor forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.device()==weight_.device() && x.scalar_type()==torch::kFloat32 && x.is_contiguous() && x.numel()==m_*k_, "invalid input");
    auto y=torch::empty({m_,1,n_}, x.options());
    float alpha=1.f, beta=0.f;
    auto stream=at::cuda::getCurrentCUDAStream(x.get_device());
    check(hipblasLtMatmul(h_, op_, &alpha, weight_.data_ptr(), a_, x.data_ptr(), b_, &beta,
          y.data_ptr(), c_, y.data_ptr(), c_, &chosen_.algo, workspace_.data_ptr(),
          chosen_.workspaceSize, stream), "matmul");
    return y;
  }
  size_t workspace_size() const { return chosen_.workspaceSize; }
};
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  pybind11::class_<Plan>(m,"Plan").def(pybind11::init<torch::Tensor,int64_t>())
    .def("forward",&Plan::forward).def_property_readonly("workspace_size",&Plan::workspace_size);
}
