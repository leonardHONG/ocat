#pragma once

#include <array>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "ocat/types.h"

namespace ocat {

enum class RequestStatus : uint8_t {
  kWaiting,
  kPrefill,
  kDecode,
  kFinished,
  kCancelled,
};

// Staged sampling plan: greedy lands in M1; temperature/top-k and top-p
// follow in later milestones; grammar masks come after M6. Later-stage
// fields are reserved here so SamplingParams can live in fixed-address GPU
// buffers without layout changes.
struct SamplingParams {
  // Fixed-size slot array keeps the struct GPU-buffer friendly. Real models
  // need more than one stop token: Qwen uses im_end plus endoftext. The
  // Python side passes a list; the binding caps it at kMaxStopTokens.
  static constexpr int kMaxStopTokens = 4;

  bool greedy = true;
  float temperature = 1.0f;  // reserved
  int top_k = 0;             // reserved (0 = disabled)
  float top_p = 1.0f;        // reserved
  int max_new_tokens = 128;
  std::array<TokenId, kMaxStopTokens> stop_token_ids{-1, -1, -1, -1};
  int num_stop_tokens = 0;
};

// Device ABI: SamplingParams is copied verbatim into fixed-address GPU
// buffers. Any field change is an ABI change and must update these asserts
// and the device-side mirror together.
static_assert(std::is_trivially_copyable_v<SamplingParams>);
static_assert(std::is_standard_layout_v<SamplingParams>);
static_assert(sizeof(SamplingParams) == 40);
static_assert(alignof(SamplingParams) == 4);

// Block tables have a single owner: the KVCacheManager. Requests are
// identified by id and scheduler-assigned slot; runtime components query the
// manager instead of carrying their own copy.
struct RequestState {
  RequestId id = -1;
  RequestStatus status = RequestStatus::kWaiting;

  std::vector<TokenId> prompt_ids;
  std::vector<TokenId> output_ids;
  int seq_len = 0;            // tokens with KV currently materialized
  int prefill_pos = 0;        // next prompt position to prefill (chunked prefill)

  SamplingParams sampling;
};

}  // namespace ocat
