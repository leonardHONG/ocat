#pragma once

#include <cstdint>

#include "ocat/types.h"

namespace ocat::kernels {

void embedding(void *output, const TokenId *token_ids, const void *weight,
               int tokens, int vocab_size, int hidden_size, DType dtype,
               Stream stream);

void residual_add(void *destination, const void *source, int64_t elements,
                  DType dtype, Stream stream);

void split_qkv(void *query, void *key, void *value, const void *packed,
               int tokens, int query_width, int key_width, int value_width,
               DType dtype, Stream stream);

void gather_rows(void *output, const void *input, const int32_t *row_indices,
                 int output_rows, int input_rows, int row_width, DType dtype,
                 Stream stream);

void gather_last_rows(void *output, const void *input,
                      const int32_t *sequence_lengths, int batch,
                      int input_rows, int row_width, DType dtype,
                      Stream stream);

}  // namespace ocat::kernels
