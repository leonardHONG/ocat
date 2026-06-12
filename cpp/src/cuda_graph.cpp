#include "ocat/cuda_graph.h"

#include <stdexcept>

namespace ocat {

struct CudaGraphManager::Impl {};  // TODO(M3)

CudaGraphManager::CudaGraphManager(const CudaGraphConfig& /*config*/) {
  throw std::runtime_error("ocat::CudaGraphManager: not implemented (M3)");
}

CudaGraphManager::~CudaGraphManager() = default;

int CudaGraphManager::select_bucket(int /*batch_size*/) const { return -1; }

void CudaGraphManager::capture(int /*bucket*/,
                               const std::function<void(Stream)>& /*step_fn*/) {
  throw std::runtime_error(
      "ocat::CudaGraphManager::capture: not implemented (M3)");
}

bool CudaGraphManager::has_graph(int /*bucket*/) const { return false; }

void CudaGraphManager::replay(int /*bucket*/, Stream /*stream*/) {
  throw std::runtime_error(
      "ocat::CudaGraphManager::replay: not implemented (M3)");
}

}  // namespace ocat
