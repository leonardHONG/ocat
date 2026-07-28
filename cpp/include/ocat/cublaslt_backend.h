#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "ocat/types.h"

namespace ocat {

enum class GemmEpilogue : uint8_t {
  kNone,
  kBias,
};

struct GemmProblem {
  int64_t m = 0;
  int64_t n = 0;
  int64_t k = 0;
  DType activation_dtype = DType::kBF16;
  DType weight_dtype = DType::kBF16;
  DType output_dtype = DType::kBF16;
  GemmEpilogue epilogue = GemmEpilogue::kNone;
};

class PreparedCublasLtMatmul {
 public:
  ~PreparedCublasLtMatmul();
  PreparedCublasLtMatmul(PreparedCublasLtMatmul &&) noexcept;
  PreparedCublasLtMatmul &operator=(PreparedCublasLtMatmul &&) noexcept;
  PreparedCublasLtMatmul(const PreparedCublasLtMatmul &) = delete;
  PreparedCublasLtMatmul &operator=(const PreparedCublasLtMatmul &) = delete;

  size_t workspace_bytes() const;
  const GemmProblem &problem() const;

  void run(const void *activation, const void *weight, void *output,
           void *workspace, size_t workspace_bytes, Stream stream) const;

 private:
  struct Impl;
  explicit PreparedCublasLtMatmul(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;

  friend class CublasLtBackend;
};

class CublasLtBackend {
 public:
  CublasLtBackend();
  ~CublasLtBackend();
  CublasLtBackend(const CublasLtBackend &) = delete;
  CublasLtBackend &operator=(const CublasLtBackend &) = delete;

  PreparedCublasLtMatmul prepare(const GemmProblem &problem,
                                 size_t max_workspace_bytes,
                                 const void *bias = nullptr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ocat
