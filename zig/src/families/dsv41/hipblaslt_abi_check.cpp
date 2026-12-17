/* Compile-time agreement between hipblaslt.zig's hand-declared values, prototypes and layouts and the installed
 * hipBLASLt headers (hipblas_abi_check.c's discipline). hipblaslt.h is C++ only, so hipcc checks this file with
 * -fsyntax-only as a step of test-dsv41-hip-host; nothing here is linked or runs. */
#include <cstddef>
#include <type_traits>
#include <hipblaslt/hipblaslt.h>

#define SAME_FN(fn, type) static_assert(std::is_same<decltype(&fn), type>::value, #fn " prototype")
#define VALUE(name, v) static_assert((long long)(name) == (long long)(v), #name " value")

VALUE(HIP_R_16BF, 14);
VALUE(HIP_R_32F, 0);
VALUE(HIPBLAS_COMPUTE_32F, 2);
VALUE(HIPBLAS_OP_N, 111);
VALUE(HIPBLAS_OP_T, 112);
VALUE(HIPBLASLT_MATMUL_DESC_TRANSA, 0);
VALUE(HIPBLASLT_MATMUL_DESC_TRANSB, 1);
static_assert(sizeof(hipblasLtMatmulAlgo_t) == 24, "hipblasLtMatmulAlgo_t");
static_assert(offsetof(hipblasLtMatmulAlgo_t, max_workspace_bytes) == 16, "hipblasLtMatmulAlgo_t.max_workspace_bytes");
static_assert(sizeof(hipblasLtMatmulHeuristicResult_t) == 56, "hipblasLtMatmulHeuristicResult_t");
static_assert(offsetof(hipblasLtMatmulHeuristicResult_t, workspaceSize) == 24, "workspaceSize");
static_assert(offsetof(hipblasLtMatmulHeuristicResult_t, state) == 32, "state");
static_assert(offsetof(hipblasLtMatmulHeuristicResult_t, wavesCount) == 36, "wavesCount");
static_assert(sizeof(hipblasLtMatmulDescAttributes_t) == 4, "hipblasLtMatmulDescAttributes_t");

SAME_FN(hipblasLtCreate, hipblasStatus_t (*)(hipblasLtHandle_t *));
SAME_FN(hipblasLtDestroy, hipblasStatus_t (*)(hipblasLtHandle_t));
SAME_FN(hipblasLtMatmulDescCreate, hipblasStatus_t (*)(hipblasLtMatmulDesc_t *, hipblasComputeType_t, hipDataType));
SAME_FN(hipblasLtMatmulDescDestroy, hipblasStatus_t (*)(hipblasLtMatmulDesc_t));
SAME_FN(hipblasLtMatmulDescSetAttribute, hipblasStatus_t (*)(hipblasLtMatmulDesc_t, hipblasLtMatmulDescAttributes_t,
                                                              const void *, size_t));
SAME_FN(hipblasLtMatrixLayoutCreate, hipblasStatus_t (*)(hipblasLtMatrixLayout_t *, hipDataType, uint64_t, uint64_t, int64_t));
SAME_FN(hipblasLtMatrixLayoutDestroy, hipblasStatus_t (*)(hipblasLtMatrixLayout_t));
SAME_FN(hipblasLtMatmulPreferenceCreate, hipblasStatus_t (*)(hipblasLtMatmulPreference_t *));
SAME_FN(hipblasLtMatmulPreferenceDestroy, hipblasStatus_t (*)(hipblasLtMatmulPreference_t));
SAME_FN(hipblasLtMatmulAlgoGetHeuristic,
        hipblasStatus_t (*)(hipblasLtHandle_t, hipblasLtMatmulDesc_t, hipblasLtMatrixLayout_t, hipblasLtMatrixLayout_t,
                            hipblasLtMatrixLayout_t, hipblasLtMatrixLayout_t, hipblasLtMatmulPreference_t, int,
                            hipblasLtMatmulHeuristicResult_t[], int *));
SAME_FN(hipblasLtMatmul,
        hipblasStatus_t (*)(hipblasLtHandle_t, hipblasLtMatmulDesc_t, const void *, const void *, hipblasLtMatrixLayout_t,
                            const void *, hipblasLtMatrixLayout_t, const void *, const void *, hipblasLtMatrixLayout_t,
                            void *, hipblasLtMatrixLayout_t, const hipblasLtMatmulAlgo_t *, void *, size_t, hipStream_t));
