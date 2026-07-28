#include "ocat/cublaslt_backend.h"

#include <sstream>
#include <stdexcept>
#include <utility>

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
#include <cublasLt.h>
#include <cuda_runtime_api.h>
#endif

namespace ocat {
namespace {

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
void check_cublas(cublasStatus_t status, const char *operation) {
  if (status == CUBLAS_STATUS_SUCCESS) return;
  std::ostringstream message;
  message << operation << " failed with cuBLAS status "
          << static_cast<int>(status);
  throw std::runtime_error(message.str());
}

void check_cuda(cudaError_t status, const char *operation) {
  if (status == cudaSuccess) return;
  std::ostringstream message;
  message << operation << " failed: " << cudaGetErrorString(status) << " ("
          << static_cast<int>(status) << ")";
  throw std::runtime_error(message.str());
}

cudaDataType_t cuda_dtype(DType dtype) {
  switch (dtype) {
    case DType::kF32:
      return CUDA_R_32F;
    case DType::kF16:
      return CUDA_R_16F;
    case DType::kBF16:
      return CUDA_R_16BF;
    default:
      throw std::invalid_argument("cuBLASLt dtype is not supported");
  }
}

void validate_problem(const GemmProblem &problem) {
  if (problem.m <= 0 || problem.n <= 0 || problem.k <= 0) {
    throw std::invalid_argument("GEMM dimensions must be positive");
  }
  if (problem.activation_dtype != problem.weight_dtype) {
    throw std::invalid_argument(
        "the cuBLASLt backend requires matching activation and weight dtypes");
  }
  cuda_dtype(problem.activation_dtype);
  cuda_dtype(problem.output_dtype);
}

struct CublasLtHandleOwner {
  cublasLtHandle_t handle = nullptr;
  int device = 0;

  ~CublasLtHandleOwner() {
    if (handle != nullptr) {
      cudaSetDevice(device);
      cublasLtDestroy(handle);
    }
  }
};
#endif

}  // namespace

struct CublasLtBackend::Impl {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  std::shared_ptr<CublasLtHandleOwner> owner;
#endif
};

struct PreparedCublasLtMatmul::Impl {
  GemmProblem problem;
  size_t workspace_bytes = 0;
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  std::shared_ptr<CublasLtHandleOwner> owner;
  cublasLtMatmulDesc_t operation = nullptr;
  cublasLtMatrixLayout_t activation_layout = nullptr;
  cublasLtMatrixLayout_t weight_layout = nullptr;
  cublasLtMatrixLayout_t output_layout = nullptr;
  cublasLtMatmulAlgo_t algorithm{};

  ~Impl() {
    if (owner != nullptr) cudaSetDevice(owner->device);
    if (output_layout != nullptr) {
      cublasLtMatrixLayoutDestroy(output_layout);
    }
    if (weight_layout != nullptr) {
      cublasLtMatrixLayoutDestroy(weight_layout);
    }
    if (activation_layout != nullptr) {
      cublasLtMatrixLayoutDestroy(activation_layout);
    }
    if (operation != nullptr) {
      cublasLtMatmulDescDestroy(operation);
    }
  }
#endif
};

CublasLtBackend::CublasLtBackend() : impl_(std::make_unique<Impl>()) {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  impl_->owner = std::make_shared<CublasLtHandleOwner>();
  check_cuda(cudaGetDevice(&impl_->owner->device), "cudaGetDevice");
  check_cublas(cublasLtCreate(&impl_->owner->handle), "cublasLtCreate");
#else
  throw std::runtime_error(
      "CublasLtBackend requires a CUDA-enabled ocat build");
#endif
}

CublasLtBackend::~CublasLtBackend() {}

PreparedCublasLtMatmul CublasLtBackend::prepare(const GemmProblem &problem,
                                                size_t max_workspace_bytes,
                                                const void *bias) const {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  check_cuda(cudaSetDevice(impl_->owner->device), "cudaSetDevice");
  validate_problem(problem);
  if (problem.epilogue == GemmEpilogue::kBias && bias == nullptr) {
    throw std::invalid_argument("bias epilogue requires a device bias");
  }
  if (problem.epilogue == GemmEpilogue::kNone && bias != nullptr) {
    throw std::invalid_argument("device bias requires the bias epilogue");
  }

  auto prepared = std::make_unique<PreparedCublasLtMatmul::Impl>();
  prepared->problem = problem;
  prepared->owner = impl_->owner;
  const cudaDataType_t input_dtype = cuda_dtype(problem.activation_dtype);
  const cudaDataType_t output_dtype = cuda_dtype(problem.output_dtype);
  check_cublas(cublasLtMatmulDescCreate(&prepared->operation,
                                        CUBLAS_COMPUTE_32F, CUDA_R_32F),
               "cublasLtMatmulDescCreate");
  const cublasOperation_t transpose_a = CUBLAS_OP_T;
  const cublasOperation_t transpose_b = CUBLAS_OP_N;
  check_cublas(cublasLtMatmulDescSetAttribute(
                   prepared->operation, CUBLASLT_MATMUL_DESC_TRANSA,
                   &transpose_a, sizeof(transpose_a)),
               "cublasLtMatmulDescSetAttribute(TRANSA)");
  check_cublas(cublasLtMatmulDescSetAttribute(
                   prepared->operation, CUBLASLT_MATMUL_DESC_TRANSB,
                   &transpose_b, sizeof(transpose_b)),
               "cublasLtMatmulDescSetAttribute(TRANSB)");
  if (problem.epilogue == GemmEpilogue::kBias) {
    const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    check_cublas(cublasLtMatmulDescSetAttribute(prepared->operation,
                                                CUBLASLT_MATMUL_DESC_EPILOGUE,
                                                &epilogue, sizeof(epilogue)),
                 "cublasLtMatmulDescSetAttribute(EPILOGUE)");
    check_cublas(cublasLtMatmulDescSetAttribute(
                     prepared->operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                     &bias, sizeof(bias)),
                 "cublasLtMatmulDescSetAttribute(BIAS_POINTER)");
  }

  check_cublas(
      cublasLtMatrixLayoutCreate(&prepared->activation_layout, input_dtype,
                                 problem.k, problem.m, problem.k),
      "cublasLtMatrixLayoutCreate(activation)");
  check_cublas(cublasLtMatrixLayoutCreate(&prepared->weight_layout, input_dtype,
                                          problem.k, problem.n, problem.k),
               "cublasLtMatrixLayoutCreate(weight)");
  check_cublas(
      cublasLtMatrixLayoutCreate(&prepared->output_layout, output_dtype,
                                 problem.n, problem.m, problem.n),
      "cublasLtMatrixLayoutCreate(output)");

  cublasLtMatmulPreference_t preference = nullptr;
  check_cublas(cublasLtMatmulPreferenceCreate(&preference),
               "cublasLtMatmulPreferenceCreate");
  try {
    check_cublas(cublasLtMatmulPreferenceSetAttribute(
                     preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                     &max_workspace_bytes, sizeof(max_workspace_bytes)),
                 "cublasLtMatmulPreferenceSetAttribute(WORKSPACE)");
    constexpr int kMaxAlgorithms = 32;
    cublasLtMatmulHeuristicResult_t results[kMaxAlgorithms]{};
    int result_count = 0;
    check_cublas(cublasLtMatmulAlgoGetHeuristic(
                     impl_->owner->handle, prepared->operation,
                     prepared->weight_layout, prepared->activation_layout,
                     prepared->output_layout, prepared->output_layout,
                     preference, kMaxAlgorithms, results, &result_count),
                 "cublasLtMatmulAlgoGetHeuristic");
    bool selected = false;
    for (int index = 0; index < result_count; ++index) {
      if (results[index].state == CUBLAS_STATUS_SUCCESS &&
          results[index].workspaceSize <= max_workspace_bytes) {
        prepared->algorithm = results[index].algo;
        prepared->workspace_bytes = results[index].workspaceSize;
        selected = true;
        break;
      }
    }
    if (!selected) {
      throw std::runtime_error(
          "cuBLASLt returned no compatible GEMM algorithm");
    }
  } catch (...) {
    cublasLtMatmulPreferenceDestroy(preference);
    throw;
  }
  cublasLtMatmulPreferenceDestroy(preference);
  return PreparedCublasLtMatmul(std::move(prepared));
#else
  (void)problem;
  (void)max_workspace_bytes;
  (void)bias;
  throw std::runtime_error(
      "cuBLASLt preparation requires a CUDA-enabled ocat build");
#endif
}

PreparedCublasLtMatmul::PreparedCublasLtMatmul(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

PreparedCublasLtMatmul::~PreparedCublasLtMatmul() = default;

PreparedCublasLtMatmul::PreparedCublasLtMatmul(
    PreparedCublasLtMatmul &&) noexcept = default;

PreparedCublasLtMatmul &PreparedCublasLtMatmul::operator=(
    PreparedCublasLtMatmul &&) noexcept = default;

size_t PreparedCublasLtMatmul::workspace_bytes() const {
  return impl_->workspace_bytes;
}

const GemmProblem &PreparedCublasLtMatmul::problem() const {
  return impl_->problem;
}

void PreparedCublasLtMatmul::run(const void *activation, const void *weight,
                                 void *output, void *workspace,
                                 size_t workspace_bytes, Stream stream) const {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  check_cuda(cudaSetDevice(impl_->owner->device), "cudaSetDevice");
  if (activation == nullptr || weight == nullptr || output == nullptr) {
    throw std::invalid_argument("cuBLASLt GEMM received a null tensor");
  }
  if (workspace_bytes < impl_->workspace_bytes) {
    throw std::invalid_argument("cuBLASLt workspace is too small");
  }
  if (impl_->workspace_bytes != 0 && workspace == nullptr) {
    throw std::invalid_argument("cuBLASLt workspace pointer is null");
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  check_cublas(
      cublasLtMatmul(impl_->owner->handle, impl_->operation, &alpha, weight,
                     impl_->weight_layout, activation, impl_->activation_layout,
                     &beta, output, impl_->output_layout, output,
                     impl_->output_layout, &impl_->algorithm, workspace,
                     workspace_bytes, reinterpret_cast<cudaStream_t>(stream)),
      "cublasLtMatmul");
#else
  (void)activation;
  (void)weight;
  (void)output;
  (void)workspace;
  (void)workspace_bytes;
  (void)stream;
  throw std::runtime_error(
      "cuBLASLt execution requires a CUDA-enabled ocat build");
#endif
}

}  // namespace ocat
