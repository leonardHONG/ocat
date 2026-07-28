#pragma once

#include <cstddef>
#include <cstdint>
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
  std::vector<int> prefill_buckets = {1, 8, 32, 128, 512, 2048, 8192};
  std::vector<int> decode_buckets = {1, 2, 4, 8};
  KernelProvider gemm_provider = KernelProvider::kCublasLt;
  KVBackend kv_backend = KVBackend::kContiguousDebug;
  LogitsMode prefill_logits_mode = LogitsMode::kLast;
  std::vector<int32_t> selected_positions;
};

class ExecutionPlanner {
 public:
  PlanBlueprint analyze(const ModelSpec &model, const ModelArtifact &artifact,
                        const DeviceInfo &device,
                        const PlannerConfig &config) const;

  ExecutableModel finalize(const PlanBlueprint &blueprint,
                           const LoadTimeBindings &bindings,
                           KernelExecutor &kernel_executor) const;
};

}  // namespace ocat
