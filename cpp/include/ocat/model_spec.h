#pragma once

#include "ocat/types.h"

namespace ocat {

enum class NormType : uint8_t {
  kRMSNorm,
  kLayerNorm,
};

enum class ActivationType : uint8_t {
  kSilu,
  kGelu,
  kReluSquared,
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

struct ModelSpec {
  int num_layers = 0;
  int hidden_size = 0;
  int intermediate_size = 0;
  int vocab_size = 0;

  int num_attention_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  int max_position_embeddings = 0;

  NormType norm_type = NormType::kRMSNorm;
  ActivationType activation = ActivationType::kSilu;
  float rms_norm_eps = 1e-6f;

  RopeConfig rope;

  bool tied_embeddings = false;
  bool qkv_bias = false;
  bool qk_norm = false;

  DType weight_dtype = DType::kBF16;
  DType activation_dtype = DType::kBF16;
  DType kv_dtype = DType::kBF16;
};

}  // namespace ocat
