#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "ocat/types.h"

namespace ocat {

// Two-level plan: eager launch (M1) → full one-token decode-step graph for
// the greedy path (M3). No piecewise stage — our decode attention kernel
// reads all dynamic metadata from fixed device buffers, so whole-step capture
// has no structural blocker. Shape changes within a bucket are handled via
// cudaGraphExecUpdate where possible, re-capture otherwise.
//
// Graph-safe rules:
//   - all buffer addresses fixed (GraphStatic/Metadata arenas)
//   - no allocation, no host sync, no cuBLASLt heuristic query inside capture
//     (algos pinned at warmup)
//   - sampling stays outside the graph until its param-buffer scheme lands
struct CudaGraphConfig {
  std::vector<int> decode_buckets = {1, 2, 4, 8, 16, 32, 48, 64};
};

class CudaGraphManager {
 public:
  explicit CudaGraphManager(const CudaGraphConfig& config);
  ~CudaGraphManager();
  CudaGraphManager(const CudaGraphManager&) = delete;
  CudaGraphManager& operator=(const CudaGraphManager&) = delete;

  // Smallest bucket >= batch_size, or -1 if none (fall back to eager).
  int select_bucket(int batch_size) const;

  // Capture step_fn (one decode step at the bucket's padded batch) on a
  // capture stream during warmup.
  void capture(int bucket, const std::function<void(Stream)>& step_fn);

  bool has_graph(int bucket) const;
  void replay(int bucket, Stream stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ocat
