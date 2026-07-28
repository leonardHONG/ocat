#pragma once

#include <cstddef>
#include <cstdint>

struct CUstream_st;

namespace ocat {

using RequestId = int64_t;
using TokenId = int32_t;

using Stream = ::CUstream_st *;

enum class DType : uint8_t {
  kF32,
  kF16,
  kBF16,
  kFP8E4M3,
  kFP8E5M2,
  kInt8,
  kInt4,
  kI32,
};

enum class ArchFamily : uint8_t {
  kAmpereSM80,
  kAdaSM89,
  kHopperSM90A,
  kBlackwellDatacenterSM100,
  kBlackwellGeForceSM120,
  kUnknown,
};

struct EngineLimits {
  int max_requests = 64;
  int max_batch_size = 8;
  int max_seq_len = 4096;
  int max_blocks_per_request = 0;
  int max_tokens_per_step = 8192;
};

ArchFamily arch_family_from_sm(int major, int minor);
size_t dtype_size_bits(DType dtype);

}  // namespace ocat
