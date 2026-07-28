#pragma once

#include <cstdint>

#include "ocat/types.h"

namespace ocat::kernels {

struct AttnShape {
  int num_q_heads;
  int num_kv_heads;
  int head_dim;
  float scale;
};

// Computes causal attention for contiguous
// [batch, sequence, heads, head_dim] tensors.
void attn_prefill_naive(void *out, const void *q, const void *k, const void *v,
                        int batch, int seq_len, const AttnShape &shape,
                        DType dtype, Stream stream);

// Reads a current-layer cache with layout
// [request, kv_head, max_seq_len, head_dim].
void attn_decode_contiguous(void *out, const void *q, const void *k_cache,
                            const void *v_cache,
                            const int32_t *sequence_indices,
                            const int32_t *seq_lens, int batch,
                            int max_requests, int max_seq_len,
                            const AttnShape &shape, DType dtype, Stream stream);

// Writes contiguous [token, kv_head, head_dim] K and V tensors into a
// current-layer cache using per-token request slots and positions.
void kv_append_contiguous(void *k_cache, void *v_cache, const void *k,
                          const void *v, const int32_t *sequence_indices,
                          const int32_t *positions, int tokens,
                          int max_requests, int max_seq_len, int num_kv_heads,
                          int head_dim, DType dtype, Stream stream);

}  // namespace ocat::kernels
