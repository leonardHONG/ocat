#pragma once

#include <cstddef>
#include <vector>

#include "ocat/execution_plan.h"
#include "ocat/model_artifact.h"
#include "ocat/model_spec.h"
#include "ocat/types.h"

namespace ocat {

struct DeviceInfo {
  int device = 0;
  int sm_major = 0;
  int sm_minor = 0;
  ArchFamily arch = ArchFamily::kUnknown;
  size_t total_memory_bytes = 0;
  bool supports_bf16 = false;
  bool supports_fp8 = false;
};

struct PlannerConfig {
  EngineLimits limits;
  int kv_block_size = 16;
  int64_t max_workspace_bytes = 64LL * 1024 * 1024;
  bool enable_cuda_graphs = true;
  std::vector<int> decode_buckets = {1, 2, 4, 8};
  KernelProvider gemm_provider = KernelProvider::kCublasLt;
};

class ExecutionPlanner {
 public:
  ExecutableModel build(const ModelSpec& model,
                        const ModelArtifact& artifact,
                        const DeviceInfo& device,
                        const PlannerConfig& config) const;
};

}  // namespace ocat
