// Native FP32-only rocBLAS plans. No tuning, handle creation or dtype/layout
// conversion in forward. All allocation, bias preparation and stream setup count.
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <ATen/ops/linear.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <rocblas/rocblas.h>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <limits>
#include <chrono>
#include <cstdint>
static_assert(sizeof(rocblas_int)==4, "Only measured LP64 ABI supported");

namespace py = pybind11;
using Tensor = at::Tensor;
using Query = rocblas_status (*)(rocblas_handle, rocblas_operation, rocblas_operation,
    rocblas_int, rocblas_int, rocblas_int, const void*, const void*, rocblas_datatype,
    rocblas_int, const void*, rocblas_datatype, rocblas_int, const void*, const void*,
    rocblas_datatype, rocblas_int, void*, rocblas_datatype, rocblas_int,
    rocblas_datatype, rocblas_gemm_algo, uint32_t, rocblas_int*, rocblas_int*);
static void check(rocblas_status s, const char* operation="rocBLAS") {
    TORCH_CHECK(s == rocblas_status_success, operation, " status ", int(s));
}

class LinearPlan {
    Tensor w_, b_;
    rocblas_handle handle_ = nullptr;
    std::shared_ptr<LinearPlan> handle_owner_;
    std::map<int64_t, int> routes_;
    int64_t k_, n_;
    void validate_parameters() {
        TORCH_CHECK(w_.is_cuda() && w_.scalar_type()==at::kFloat && w_.dim()==2 && w_.is_contiguous(),
                    "FP32 row-major weight required");
        k_=w_.size(1); n_=w_.size(0);
        TORCH_CHECK(b_.device()==w_.device() && b_.scalar_type()==at::kFloat && b_.dim()==1 &&
                    b_.numel()==n_ && b_.is_contiguous(), "FP32 contiguous bias required");
    }
    void validate(const Tensor& x) const {
        TORCH_CHECK(!at::GradMode::is_enabled(), "Inference mode required");
        TORCH_CHECK(x.is_cuda() && x.device() == w_.device() && x.scalar_type() == at::kFloat,
                    "Plan requires same-device FP32 input");
        TORCH_CHECK(x.dim() >= 2 && x.is_contiguous() && x.size(-1) == k_,
                    "Unproven input layout; no implicit copy");
        TORCH_CHECK(x.numel()/k_ <= std::numeric_limits<rocblas_int>::max(), "M overflow");
    }
    void stream() { check(rocblas_set_stream(handle_, at::cuda::getCurrentCUDAStream(w_.get_device()))); }
    Tensor execute(const Tensor& x, int index, std::map<std::string,double>* timing=nullptr) {
        auto begin=timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        validate(x);
        if (index == -2) return at::linear(x, w_, b_); // Explicit preselected ATen route.
        c10::cuda::CUDAGuard guard(x.device());
        stream();
        auto shape = x.sizes().vec(); shape.back() = n_;
        auto y = at::empty(shape, x.options());
        y.copy_(b_.expand(shape)); // Same bias initialization, counted, beta=1.
        float alpha = 1.f, beta = 1.f;
        rocblas_int m = n_, n = x.numel()/k_, k = k_;
        auto setup_end=timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (index == -1) {
            check(rocblas_sgemm(handle_, rocblas_operation_transpose, rocblas_operation_none,
                m, n, k, &alpha, w_.data_ptr<float>(), k, x.data_ptr<float>(), k,
                &beta, y.data_ptr<float>(), m));
        } else {
            TORCH_CHECK(index > 0 && index != 8880, "Invalid or explicitly retired solution");
            check(rocblas_gemm_ex(handle_, rocblas_operation_transpose, rocblas_operation_none,
                m, n, k, &alpha, w_.data_ptr(), rocblas_datatype_f32_r, k,
                x.data_ptr(), rocblas_datatype_f32_r, k, &beta, y.data_ptr(),
                rocblas_datatype_f32_r, m, y.data_ptr(), rocblas_datatype_f32_r, m,
                rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, index, rocblas_gemm_flags_none));
        }
        if(timing) {
            auto end=std::chrono::steady_clock::now();
            (*timing)["validation_stream_allocate_bias_host_us"]=std::chrono::duration<double,std::micro>(setup_end-begin).count();
            (*timing)["blas_enqueue_host_us"]=std::chrono::duration<double,std::micro>(end-setup_end).count();
        }
        return y;
    }
public:
    LinearPlan(Tensor w, Tensor b, std::map<int64_t, int> routes):w_(w), b_(b), routes_(routes) {
        validate_parameters();
        c10::cuda::CUDAGuard guard(w.device());
        check(rocblas_create_handle(&handle_), "rocblas_create_handle");
        // Set once, never toggle inside a Linear/MLP call.
        check(rocblas_set_pointer_mode(handle_, rocblas_pointer_mode_host), "rocblas_set_pointer_mode");
        check(rocblas_set_atomics_mode(handle_, rocblas_atomics_allowed), "rocblas_set_atomics_mode");
        check(rocblas_set_math_mode(handle_, rocblas_default_math), "rocblas_set_math_mode");
    }
    // The caller must keep all plans sharing this owner on one ordered stream.
    // Keeping the owner alive also keeps its rocBLAS workspace alive for Graphs.
    LinearPlan(Tensor w, Tensor b, std::map<int64_t, int> routes,
               std::shared_ptr<LinearPlan> owner):w_(w), b_(b), handle_owner_(owner), routes_(routes) {
        validate_parameters();
        TORCH_CHECK(owner && owner->handle_ && owner->w_.device()==w_.device(),
                    "A live same-device handle owner is required");
        handle_=owner->handle_;
    }
    ~LinearPlan() { if (handle_ && !handle_owner_) rocblas_destroy_handle(handle_); }
    uintptr_t handle_id() const { return reinterpret_cast<uintptr_t>(handle_); }
    Tensor run(Tensor x, int index) { return execute(x, index); }
    Tensor forward(Tensor x) {
        validate(x);
        auto it=routes_.find(x.numel()/k_);
        TORCH_CHECK(it!=routes_.end(), "M not in frozen plan; no search/fallback");
        return execute(x, it->second);
    }
    py::dict diagnose(Tensor x, int index) {
        std::map<std::string,double> timing;
        auto y=execute(x,index,&timing);
        py::dict result;
        result["output"]=y; result["timing"]=timing;
        return result;
    }
    std::vector<int> enumerate(Tensor x) {
        validate(x);
        c10::cuda::CUDAGuard guard(x.device()); stream();
        Dl_info info{};
        TORCH_CHECK(dladdr(reinterpret_cast<void*>(&rocblas_gemm_ex), &info), "Cannot locate linked rocBLAS");
        void* library=dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
        TORCH_CHECK(library, "Cannot inspect linked rocBLAS");
        auto query = reinterpret_cast<Query>(dlsym(library, "rocblas_gemm_ex_get_solutions"));
        dlclose(library);
        TORCH_CHECK(query, "Missing runtime symbol rocblas_gemm_ex_get_solutions");
        auto y = at::empty({x.numel()/k_,n_},x.options());
        float alpha=1.f, beta=1.f;
        rocblas_int count=0, m=n_, n=x.numel()/k_, k=k_;
        auto call=[&](rocblas_int* list, rocblas_int* size) {
            return query(handle_,rocblas_operation_transpose,rocblas_operation_none,m,n,k,
                &alpha,w_.data_ptr(),rocblas_datatype_f32_r,k,x.data_ptr(),rocblas_datatype_f32_r,k,
                &beta,y.data_ptr(),rocblas_datatype_f32_r,m,y.data_ptr(),rocblas_datatype_f32_r,m,
                rocblas_datatype_f32_r,rocblas_gemm_algo_standard,rocblas_gemm_flags_none,list,size);
        };
        check(call(nullptr,&count));
        TORCH_CHECK(count>=0 && count<100000, "Invalid solution count");
        std::vector<rocblas_int> indices(count);
        if(count) check(call(indices.data(),&count));
        indices.resize(count);
        return std::vector<int>(indices.begin(),indices.end());
    }
};
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<LinearPlan,std::shared_ptr<LinearPlan>>(m,"LinearPlan")
        .def(py::init<Tensor,Tensor,std::map<int64_t,int>>())
        .def(py::init<Tensor,Tensor,std::map<int64_t,int>,std::shared_ptr<LinearPlan>>())
        .def_property_readonly("handle_id",&LinearPlan::handle_id)
        .def("run",&LinearPlan::run).def("forward",&LinearPlan::forward)
        .def("enumerate",&LinearPlan::enumerate).def("diagnose",&LinearPlan::diagnose);
    m.def("library",[](){ Dl_info info{};
        TORCH_CHECK(dladdr(reinterpret_cast<void*>(&rocblas_gemm_ex), &info), "Cannot locate rocBLAS");
        return std::string(info.dli_fname); });
    m.def("version",[](){char s[1024]={0}; check(rocblas_get_version_string(s,sizeof(s))); return std::string(s);});
}
