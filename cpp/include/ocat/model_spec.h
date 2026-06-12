#pragma once

#include <cstdint>

#include "ocat/types.h"

namespace ocat {

// Informational only: the Python converter uses it for weight-name mapping.
// Runtime and kernels never branch on family — feature flags only (ADR-006).
enum class ModelFamily : uint8_t {
  kLlama,
  kQwen2,
  kQwen3,
};

enum class NormType : uint8_t {
  kRMSNorm,
  kLayerNorm,
};

enum class RopeScalingType : uint8_t {
  kNone,
  kLinear,
  kDynamicNTK,
  kLlama3,
  kYarn,
};

struct RopeConfig {
  float theta = 10000.0f;
  RopeScalingType scaling_type = RopeScalingType::kNone;
  float factor = 1.0f;
  float low_freq_factor = 0.0f;
  float high_freq_factor = 0.0f;
  int original_max_position_embeddings = 0;
};

// Resolved description of a dense decoder-only model. The converter maps raw
// HF config fields onto these flags exactly once; the spec never mirrors raw
// config, so there is a single source of truth (ADR-006).
struct ModelSpec {
  ModelFamily family = ModelFamily::kLlama;

  int num_layers = 0;
  int hidden_size = 0;
  int intermediate_size = 0;
  int num_q_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;  // independent: Qwen3 decouples it from hidden/num_heads
  int vocab_size = 0;
  int max_position_embeddings = 0;

  NormType norm_type = NormType::kRMSNorm;
  float rms_norm_eps = 1e-6f;

  RopeConfig rope;

  bool tie_word_embeddings = false;  // Qwen3-0.6B, Qwen2.5 small
  bool qkv_bias = false;             // Qwen2-style
  bool o_proj_bias = false;
  bool mlp_bias = false;
  bool qk_norm = false;              // Qwen3 per-head q/k RMSNorm
  bool sliding_window = false;       // reserved, not implemented in v0
  int sliding_window_size = 0;

  DType weight_dtype = DType::kBF16;
  DType activation_dtype = DType::kBF16;
  DType kv_dtype = DType::kBF16;
};

}  // namespace ocat
