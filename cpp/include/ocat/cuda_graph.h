#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "ocat/types.h"

namespace ocat {

struct CudaGraphConfig {
  std::vector<int> decode_buckets = {1, 2, 4, 8, 16, 32, 48, 64};
};

class CudaGraphManager {
 public:
  explicit CudaGraphManager(const CudaGraphConfig &config);
  ~CudaGraphManager();
  CudaGraphManager(const CudaGraphManager &) = delete;
  CudaGraphManager &operator=(const CudaGraphManager &) = delete;

  int select_bucket(int batch_size) const;

  void capture(int bucket, const std::function<void(Stream)> &step_fn);

  bool has_graph(int bucket) const;
  void replay(int bucket, Stream stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ocat
