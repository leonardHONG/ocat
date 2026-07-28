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

struct SamplingParams {
  static constexpr int kMaxStopTokens = 4;

  bool greedy = true;
  float temperature = 1.0f;
  int top_k = 0;
  float top_p = 1.0f;
  int max_new_tokens = 128;
  std::array<TokenId, kMaxStopTokens> stop_token_ids{-1, -1, -1, -1};
  int num_stop_tokens = 0;
};

static_assert(std::is_trivially_copyable_v<SamplingParams>);
static_assert(std::is_standard_layout_v<SamplingParams>);
static_assert(sizeof(SamplingParams) == 40);
static_assert(alignof(SamplingParams) == 4);

struct RequestState {
  RequestId id = -1;
  RequestStatus status = RequestStatus::kWaiting;

  std::vector<TokenId> prompt_ids;
  std::vector<TokenId> output_ids;
  int seq_len = 0;
  int prefill_pos = 0;

  SamplingParams sampling;
};

}  // namespace ocat
