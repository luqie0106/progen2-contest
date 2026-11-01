// Numerical gate only. Does not install any model routing or epilogue.
#include "solution_inventory.cpp"

extern "C" int outproj_numerical_call(void* handle, int32_t logical_m,
                                      const void* weight, const void* input,
                                      void* output, int32_t solution) {
    const float alpha = 1.0f, beta = 0.0f;
    return int(rocblas_gemm_ex(
        reinterpret_cast<rocblas_handle>(handle),
        rocblas_operation_transpose, rocblas_operation_none,
        1536, logical_m, 1536, &alpha,
        weight, rocblas_datatype_f32_r, 1536,
        input, rocblas_datatype_f32_r, 1536, &beta,
        output, rocblas_datatype_f32_r, 1536,
        output, rocblas_datatype_f32_r, 1536,
        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index,
        solution, rocblas_gemm_flags_none));
}
