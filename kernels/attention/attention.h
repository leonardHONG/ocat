#pragma once

#include <cstdint>

#include "ocat/types.h"

namespace ocat::kernels {

// Attention backends, staged:
//   M1: naive prefill + contiguous-KV decode — correctness backends.
//       The contiguous path stays available permanently for debugging
//       (fastest bisection tool when the paged path breaks).
//   M2: paged decode attention over NHD blocks
//       [num_blocks, block_size, num_kv_heads, head_dim],
//       reading seq_lens / block_tables from fixed device buffers
//       (graph-safe), split-KV for long contexts.
//   M4: chunked-prefill append attention (q chunk vs existing paged KV +
//       itself) — the single biggest kernel work item of that milestone.
//   M5: FP8 KV with in-kernel dequant, scales [layer, block, kv_head].

struct AttnShape {
  int num_q_heads;
  int num_kv_heads;
  int head_dim;
  float scale;
};

// M1 prefill: q/k/v contiguous [tokens, heads, head_dim], causal.
void attn_prefill_naive(void* out, const void* q, const void* k,
                        const void* v, int batch, int seq_len,
                        const AttnShape& shape, DType dtype, Stream stream);

// M1 decode against the contiguous debug KV layout
// [layer, batch, kv_head, max_seq_len, head_dim].
void attn_decode_contiguous(void* out, const void* q, const void* k_cache,
                            const void* v_cache, const int32_t* seq_lens,
                            int batch, int max_seq_len, const AttnShape& shape,
                            DType dtype, Stream stream);

// M2 decode against paged NHD KV. All dynamic metadata via device pointers.
void attn_decode_paged(void* out, const void* q, const void* kv_pool,
                       const int32_t* block_tables, const int32_t* seq_lens,
                       int batch, int block_size, int max_blocks_per_request,
                       const AttnShape& shape, DType q_dtype, DType kv_dtype,
                       Stream stream);

}  // namespace ocat::kernels
