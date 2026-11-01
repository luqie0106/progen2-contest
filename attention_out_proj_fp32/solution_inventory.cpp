// P0 only: query supported indices; never invoke a GEMM.
#define ROCBLAS_BETA_FEATURES_API
#include <rocblas/rocblas.h>
#include <cstdint>

static_assert(sizeof(rocblas_int) == sizeof(int32_t), "Expected 32-bit rocblas_int");

extern "C" int outproj_inventory_create(void* stream, void** output) {
    rocblas_handle handle = nullptr;
    auto status = rocblas_create_handle(&handle);
    if(status != rocblas_status_success) return int(status);
    status = rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host);
    if(status == rocblas_status_success)
        status = rocblas_set_atomics_mode(handle, rocblas_atomics_allowed);
    if(status == rocblas_status_success)
        status = rocblas_set_stream(handle, reinterpret_cast<hipStream_t>(stream));
    if(status != rocblas_status_success) {
        rocblas_destroy_handle(handle);
        return int(status);
    }
    *output = reinterpret_cast<void*>(handle);
    return 0;
}

extern "C" int outproj_inventory_destroy(void* handle) {
    return int(rocblas_destroy_handle(reinterpret_cast<rocblas_handle>(handle)));
}

extern "C" int outproj_inventory_query(void* handle, int32_t logical_m,
                                       const void* weight, const void* input, void* output,
                                       int32_t* indices, int32_t* count) {
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major Y = X W^T, observed column-major sgemm T,N,1536,M,1536.
    // Identical FP32 datatypes and alpha/beta/leading dimensions. C aliases D.
    return int(rocblas_gemm_ex_get_solutions(
        reinterpret_cast<rocblas_handle>(handle),
        rocblas_operation_transpose, rocblas_operation_none,
        1536, logical_m, 1536, &alpha,
        weight, rocblas_datatype_f32_r, 1536,
        input, rocblas_datatype_f32_r, 1536, &beta,
        output, rocblas_datatype_f32_r, 1536,
        output, rocblas_datatype_f32_r, 1536,
        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index,
        rocblas_gemm_flags_none, indices, count));
}
