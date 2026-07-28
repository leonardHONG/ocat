#include "ocat/cuda_graph.h"

#include <algorithm>
#include <map>
#include <sstream>
#include <stdexcept>

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace ocat {
namespace {

#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
void check_cuda(cudaError_t status, const char *operation) {
  if (status == cudaSuccess) return;
  std::ostringstream message;
  message << operation << " failed: " << cudaGetErrorString(status) << " ("
          << static_cast<int>(status) << ")";
  throw std::runtime_error(message.str());
}
#endif

}  // namespace

struct CudaGraphManager::Impl {
  std::vector<int> buckets;
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  struct Graph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
  };

  int device = 0;
  cudaStream_t capture_stream = nullptr;
  std::map<int, Graph> graphs;
#endif
};

CudaGraphManager::CudaGraphManager(const CudaGraphConfig &config)
    : impl_(std::make_unique<Impl>()) {
  impl_->buckets = config.decode_buckets;
  std::sort(impl_->buckets.begin(), impl_->buckets.end());
  impl_->buckets.erase(
      std::unique(impl_->buckets.begin(), impl_->buckets.end()),
      impl_->buckets.end());
  if (impl_->buckets.empty() || impl_->buckets.front() <= 0) {
    throw std::invalid_argument("CUDA graph buckets must be positive");
  }
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  check_cuda(cudaGetDevice(&impl_->device), "cudaGetDevice");
  check_cuda(
      cudaStreamCreateWithFlags(&impl_->capture_stream, cudaStreamNonBlocking),
      "cudaStreamCreateWithFlags(graph capture)");
#endif
}

CudaGraphManager::~CudaGraphManager() {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  if (impl_ == nullptr) return;
  cudaSetDevice(impl_->device);
  if (impl_->capture_stream != nullptr) {
    cudaStreamSynchronize(impl_->capture_stream);
  }
  for (auto &[bucket, graph] : impl_->graphs) {
    static_cast<void>(bucket);
    if (graph.executable != nullptr) {
      cudaGraphExecDestroy(graph.executable);
    }
    if (graph.graph != nullptr) cudaGraphDestroy(graph.graph);
  }
  if (impl_->capture_stream != nullptr) {
    cudaStreamDestroy(impl_->capture_stream);
  }
#endif
}

int CudaGraphManager::select_bucket(int batch_size) const {
  if (batch_size <= 0) {
    throw std::invalid_argument("batch_size must be positive");
  }
  const auto bucket = std::lower_bound(impl_->buckets.begin(),
                                       impl_->buckets.end(), batch_size);
  return bucket == impl_->buckets.end() ? -1 : *bucket;
}

void CudaGraphManager::capture(int bucket,
                               const std::function<void(Stream)> &step_fn) {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
  if (!std::binary_search(impl_->buckets.begin(), impl_->buckets.end(),
                          bucket)) {
    throw std::invalid_argument("CUDA graph bucket is not configured");
  }
  if (!step_fn) {
    throw std::invalid_argument("CUDA graph capture function is empty");
  }
  check_cuda(cudaStreamBeginCapture(impl_->capture_stream,
                                    cudaStreamCaptureModeThreadLocal),
             "cudaStreamBeginCapture");
  cudaGraph_t captured = nullptr;
  try {
    step_fn(reinterpret_cast<Stream>(impl_->capture_stream));
    check_cuda(cudaStreamEndCapture(impl_->capture_stream, &captured),
               "cudaStreamEndCapture");
  } catch (...) {
    cudaStreamEndCapture(impl_->capture_stream, &captured);
    if (captured != nullptr) cudaGraphDestroy(captured);
    throw;
  }

  cudaGraphExec_t executable = nullptr;
  try {
#if CUDART_VERSION >= 12000
    check_cuda(cudaGraphInstantiate(&executable, captured, 0),
               "cudaGraphInstantiate");
#else
    check_cuda(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0),
               "cudaGraphInstantiate");
#endif
  } catch (...) {
    cudaGraphDestroy(captured);
    throw;
  }
  auto existing = impl_->graphs.find(bucket);
  if (existing != impl_->graphs.end()) {
    if (existing->second.executable != nullptr) {
      cudaGraphExecDestroy(existing->second.executable);
    }
    if (existing->second.graph != nullptr) {
      cudaGraphDestroy(existing->second.graph);
    }
    existing->second = Impl::Graph{captured, executable};
  } else {
    try {
      impl_->graphs.emplace(bucket, Impl::Graph{captured, executable});
    } catch (...) {
      cudaGraphExecDestroy(executable);
      cudaGraphDestroy(captured);
      throw;
    }
  }
#else
  (void)bucket;
  (void)step_fn;
  throw std::runtime_error(
      "CUDA graph capture requires a CUDA-enabled ocat build");
#endif
}

bool CudaGraphManager::has_graph(int bucket) const {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  return impl_->graphs.contains(bucket);
#else
  (void)bucket;
  return false;
#endif
}

void CudaGraphManager::replay(int bucket, Stream stream) {
#if defined(OCAT_ENABLE_CUDA) && OCAT_ENABLE_CUDA
  check_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
  const auto graph = impl_->graphs.find(bucket);
  if (graph == impl_->graphs.end()) {
    throw std::invalid_argument("CUDA graph bucket has not been captured");
  }
  if (stream == nullptr) {
    throw std::invalid_argument("CUDA graph replay stream is null");
  }
  check_cuda(cudaGraphLaunch(graph->second.executable,
                             reinterpret_cast<cudaStream_t>(stream)),
             "cudaGraphLaunch");
#else
  (void)bucket;
  (void)stream;
  throw std::runtime_error(
      "CUDA graph replay requires a CUDA-enabled ocat build");
#endif
}

}  // namespace ocat
