#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "ocat/model_spec.h"
#include "ocat/types.h"

namespace ocat {

// Non-owning view of a device tensor inside an arena.
struct TensorRef {
  void* data = nullptr;
  DType dtype = DType::kBF16;
  std::array<int64_t, 4> shape{};  // trailing unused dims = 0
};

// data == nullptr means the tensor is absent.
using OptionalTensorRef = TensorRef;

enum class OpType : uint8_t {
  kEmbedding,
  kRmsNorm,
  kQkvProj,
  kQkNorm,
  kRope,
  kKvAppend,
  kAttnPrefill,
  kAttnDecode,
  kOProj,
  kGateUpProj,
  kSiluMul,
  kDownProj,
  kFinalNorm,
  kLmHead,
  kSampling,
};

struct AttentionPlan {
  int num_q_heads = 0;
  int num_kv_heads = 0;
  int head_dim = 0;
  float scale = 0.0f;
  bool qk_norm = false;
};

struct MlpPlan {
  int intermediate_size = 0;
};

// LayerPlan keeps the model's real structure: separate projections, optional
// biases and norms. The reference and debug paths read this. Fusion is a
// planner decision, never a loader side effect.
struct AttentionWeights {
  TensorRef q_proj_weight;
  TensorRef k_proj_weight;
  TensorRef v_proj_weight;
  TensorRef o_proj_weight;

  OptionalTensorRef q_proj_bias;
  OptionalTensorRef k_proj_bias;
  OptionalTensorRef v_proj_bias;
  OptionalTensorRef o_proj_bias;

  OptionalTensorRef q_norm_weight;  // Qwen3
  OptionalTensorRef k_norm_weight;  // Qwen3
};

struct MlpWeights {
  TensorRef gate_proj_weight;
  TensorRef up_proj_weight;
  TensorRef down_proj_weight;

  OptionalTensorRef gate_proj_bias;
  OptionalTensorRef up_proj_bias;
  OptionalTensorRef down_proj_bias;
};

struct LayerPlan {
  TensorRef input_norm_weight;
  TensorRef post_attn_norm_weight;
  AttentionWeights attn;
  MlpWeights mlp;
  AttentionPlan attn_shape;
  MlpPlan mlp_shape;
};

// Fused execution view consumed by the ModelRunner. Fused tensors are
// materialized at convert time and recorded in layout.json; the loader fills
// this without copying, and the unfused LayerPlan refs alias slices of the
// same storage.
struct FusedLayerPlan {
  TensorRef qkv_weight;            // [q; k; v]
  OptionalTensorRef qkv_bias;
  TensorRef o_proj_weight;
  TensorRef gate_up_weight;        // [gate; up]
  OptionalTensorRef gate_up_bias;
  TensorRef down_proj_weight;
  OptionalTensorRef q_norm_weight;
  OptionalTensorRef k_norm_weight;
  AttentionPlan attn_shape;
  MlpPlan mlp_shape;
};

struct KernelPlan {
  OpType op;
  ArchFamily arch;
  DType in_dtype;
  DType out_dtype;
  DType kv_dtype;        // attention/KV ops only
  int batch_bucket = -1; // -1 = bucket-independent
  void* fn = nullptr;    // resolved via kernels/include/ocat/kernels/dispatch.h
};

struct MemoryPlan {
  int64_t weight_bytes = 0;
  int64_t activation_bytes = 0;
  int64_t kv_pool_bytes = 0;
  int64_t workspace_bytes = 0;
  int64_t graph_static_bytes = 0;
  int64_t metadata_bytes = 0;
};

// Two-level graph plan: eager, then a full one-token decode-step graph for
// the greedy path. Dynamic features may add partial graphs later.
struct GraphPlan {
  std::vector<int> decode_buckets;  // first stage: {1, 2, 4, 8}
  bool full_step_graph = false;
};

struct PlannerInputs {
  ArchFamily arch = ArchFamily::kUnknown;
  // The planner validates these and derives the dependent fields, e.g.
  // max_blocks_per_request from max_seq_len and kv_block_size.
  EngineLimits limits;
  DType activation_dtype = DType::kBF16;
  int kv_block_size = 16;
  DType kv_dtype = DType::kBF16;
};

struct ExecutionPlan {
  TensorRef embedding;          // == lm_head when spec.tie_word_embeddings
  TensorRef final_norm_weight;
  TensorRef lm_head;
  std::vector<LayerPlan> layers;
  std::vector<FusedLayerPlan> fused_layers;
  std::vector<KernelPlan> kernels;
  EngineLimits limits;          // validated; downstream components size
                                // their fixed buffers from this copy
  MemoryPlan memory;
  GraphPlan graph;
};

// Narrow waist of the runtime: every cross-cutting decision — dtype, KV
// layout, fusion, graph buckets, arch dispatch, memory budget — is made here
// once, instead of being scattered across runtime branches and kernels.
class ExecutionPlanner {
 public:
  static ExecutionPlan plan(const ModelSpec& spec, const PlannerInputs& inputs);
};

}  // namespace ocat
