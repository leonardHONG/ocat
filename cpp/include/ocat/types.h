#pragma once

#include <cstddef>
#include <cstdint>

namespace ocat {

using RequestId = int64_t;
using TokenId = int32_t;

// Forward declaration of the CUDA stream handle so public headers stay free
// of CUDA includes (CUstream_st* == cudaStream_t).
struct CUstream_st;
using Stream = CUstream_st*;

enum class DType : uint8_t {
  kF32,
  kF16,
  kBF16,
  kFP8E4M3,  // M4: weight-only FP8 / FP8 KV
  kFP8E5M2,  // M4
  kInt8,     // reserved
  kInt4,     // M4: W4A16
};

// The four families are dispatched separately. SM120 (GeForce Blackwell) is
// NOT SM100 (datacenter Blackwell): different low-level instructions, library
// support, and compile targets — its programming model is closer to Ada.
enum class ArchFamily : uint8_t {
  kAdaSM89,                   // 8.9: RTX 4090 / L40S / L4
  kHopperSM90A,               // 9.0: H100 / H200 (TMA, wgmma)
  kBlackwellDatacenterSM100,  // 10.x: B200 / GB200 (tcgen05, TMEM)
  kBlackwellGeForceSM120,     // 12.x: RTX 50 / RTX PRO Blackwell
  kUnknown,
};

// Fixed capacity contract, decided once by the ExecutionPlanner and shared by
// the KV cache manager, scheduler and graph static buffers. These sizes
// determine every fixed-address GPU buffer; graph safety depends on fixed
// sizes as much as on fixed addresses, so nothing may exceed them at runtime.
struct EngineLimits {
  int max_requests = 64;           // metadata rows, scheduler admission cap
  int max_batch_size = 8;          // decode batch ceiling, largest graph bucket
  int max_seq_len = 4096;
  int max_blocks_per_request = 0;  // block-table width; the planner derives it
                                   // from max_seq_len and the KV block size
  int max_tokens_per_step = 8192;  // slot-mapping size, prefill budget ceiling
};

ArchFamily arch_family_from_sm(int major, int minor);
size_t dtype_size_bits(DType dtype);

}  // namespace ocat
