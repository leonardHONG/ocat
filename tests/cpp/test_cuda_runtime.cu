#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "attention/attention.h"
#include "basic/basic.h"
#include "ocat/cublaslt_backend.h"
#include "ocat/cuda_graph.h"
#include "ocat/memory_pool.h"
#include "ocat/model_spec.h"
#include "rmsnorm/rmsnorm.h"
#include "rope/rope.h"
#include "sampling/sampling.h"
#include "silu_mul/silu_mul.h"

namespace {

using namespace ocat;

void check(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t size) : size_(size) {
    check_cuda(cudaMalloc(reinterpret_cast<void **>(&data_), size * sizeof(T)),
               "cudaMalloc");
  }

  ~DeviceBuffer() {
    if (data_ != nullptr) cudaFree(data_);
  }

  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;

  T *data() { return data_; }
  const T *data() const { return data_; }
  size_t size() const { return size_; }

 private:
  T *data_ = nullptr;
  size_t size_ = 0;
};

std::vector<__nv_bfloat16> to_bf16(const std::vector<float> &values) {
  std::vector<__nv_bfloat16> converted(values.size());
  std::transform(values.begin(), values.end(), converted.begin(),
                 [](float value) { return __float2bfloat16(value); });
  return converted;
}

std::vector<float> from_bf16(const std::vector<__nv_bfloat16> &values) {
  std::vector<float> converted(values.size());
  std::transform(values.begin(), values.end(), converted.begin(),
                 [](__nv_bfloat16 value) { return __bfloat162float(value); });
  return converted;
}

template <typename T>
void copy_to_device(DeviceBuffer<T> &destination,
                    const std::vector<T> &source) {
  check(destination.size() == source.size(), "copy_to_device size mismatch");
  check_cuda(cudaMemcpy(destination.data(), source.data(),
                        source.size() * sizeof(T), cudaMemcpyHostToDevice),
             "cudaMemcpy H2D");
}

template <typename T>
std::vector<T> copy_from_device(const DeviceBuffer<T> &source) {
  std::vector<T> result(source.size());
  check_cuda(cudaMemcpy(result.data(), source.data(), result.size() * sizeof(T),
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy D2H");
  return result;
}

void check_close(const std::vector<float> &actual,
                 const std::vector<float> &expected, float tolerance,
                 const char *label) {
  check(actual.size() == expected.size(),
        std::string(label) + " size mismatch");
  for (size_t index = 0; index < actual.size(); ++index) {
    if (std::abs(actual[index] - expected[index]) > tolerance) {
      throw std::runtime_error(std::string(label) + " mismatch at " +
                               std::to_string(index) +
                               ": actual=" + std::to_string(actual[index]) +
                               " expected=" + std::to_string(expected[index]));
    }
  }
}

Stream ocat_stream(cudaStream_t stream) {
  return reinterpret_cast<Stream>(stream);
}

void test_basic_kernels(cudaStream_t stream) {
  const std::vector<float> weight_values = {
      0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f};
  const auto weights = to_bf16(weight_values);
  const std::vector<TokenId> token_ids = {2, 0};
  DeviceBuffer<__nv_bfloat16> device_weights(weights.size());
  DeviceBuffer<TokenId> device_tokens(token_ids.size());
  DeviceBuffer<__nv_bfloat16> device_output(8);
  copy_to_device(device_weights, weights);
  copy_to_device(device_tokens, token_ids);
  kernels::embedding(device_output.data(), device_tokens.data(),
                     device_weights.data(), 2, 3, 4, DType::kBF16,
                     ocat_stream(stream));
  check_cuda(cudaStreamSynchronize(stream), "embedding synchronize");
  check_close(from_bf16(copy_from_device(device_output)),
              {8.0f, 9.0f, 10.0f, 11.0f, 0.0f, 1.0f, 2.0f, 3.0f}, 0.01f,
              "embedding");

  const auto residual_source =
      to_bf16({1.0f, -1.0f, 0.5f, 2.0f, 3.0f, 4.0f, -2.0f, 1.0f});
  DeviceBuffer<__nv_bfloat16> device_source(residual_source.size());
  copy_to_device(device_source, residual_source);
  kernels::residual_add(device_output.data(), device_source.data(), 8,
                        DType::kBF16, ocat_stream(stream));
  check_cuda(cudaStreamSynchronize(stream), "residual synchronize");
  check_close(from_bf16(copy_from_device(device_output)),
              {9.0f, 8.0f, 10.5f, 13.0f, 3.0f, 5.0f, 0.0f, 4.0f}, 0.05f,
              "residual_add");

  const std::vector<int32_t> rows = {1, 0};
  DeviceBuffer<int32_t> device_rows(rows.size());
  DeviceBuffer<__nv_bfloat16> device_gathered(8);
  copy_to_device(device_rows, rows);
  kernels::gather_rows(device_gathered.data(), device_output.data(),
                       device_rows.data(), 2, 2, 4, DType::kBF16,
                       ocat_stream(stream));
  check_cuda(cudaStreamSynchronize(stream), "gather synchronize");
  check_close(from_bf16(copy_from_device(device_gathered)),
              {3.0f, 5.0f, 0.0f, 4.0f, 9.0f, 8.0f, 10.5f, 13.0f}, 0.05f,
              "gather_rows");
}

void test_norm_and_activation(cudaStream_t stream) {
  const std::vector<float> input_values = {1.0f,  2.0f, 3.0f, 4.0f,
                                           -1.0f, 0.5f, 2.0f, -3.0f};
  const std::vector<float> weight_values = {1.0f, 0.5f, 1.5f, 2.0f};
  const auto input = to_bf16(input_values);
  const auto weights = to_bf16(weight_values);
  DeviceBuffer<__nv_bfloat16> device_input(input.size());
  DeviceBuffer<__nv_bfloat16> device_weights(weights.size());
  DeviceBuffer<__nv_bfloat16> device_output(input.size());
  copy_to_device(device_input, input);
  copy_to_device(device_weights, weights);
  kernels::rmsnorm(device_output.data(), device_input.data(),
                   device_weights.data(), 2, 4, 1e-6f, DType::kBF16,
                   ocat_stream(stream));
  check_cuda(cudaStreamSynchronize(stream), "RMSNorm synchronize");

  std::vector<float> expected(input_values.size());
  for (int row = 0; row < 2; ++row) {
    float square_sum = 0.0f;
    for (int column = 0; column < 4; ++column) {
      const float value = input_values[row * 4 + column];
      square_sum += value * value;
    }
    const float inverse = 1.0f / std::sqrt(square_sum / 4.0f + 1e-6f);
    for (int column = 0; column < 4; ++column) {
      expected[row * 4 + column] =
          input_values[row * 4 + column] * inverse * weight_values[column];
    }
  }
  check_close(from_bf16(copy_from_device(device_output)), expected, 0.03f,
              "RMSNorm");

  const std::vector<float> gate_up_values = {1.0f, -2.0f, 0.5f,
                                             3.0f, 2.0f,  -1.0f};
  const auto gate_up = to_bf16(gate_up_values);
  DeviceBuffer<__nv_bfloat16> device_gate_up(gate_up.size());
  DeviceBuffer<__nv_bfloat16> device_silu(3);
  copy_to_device(device_gate_up, gate_up);
  kernels::silu_mul(device_silu.data(), device_gate_up.data(), 1, 3,
                    DType::kBF16, ocat_stream(stream));
  check_cuda(cudaStreamSynchronize(stream), "SiLU synchronize");
  std::vector<float> silu_expected(3);
  for (int index = 0; index < 3; ++index) {
    const float gate = gate_up_values[index];
    silu_expected[index] =
        gate / (1.0f + std::exp(-gate)) * gate_up_values[3 + index];
  }
  check_close(from_bf16(copy_from_device(device_silu)), silu_expected, 0.03f,
              "silu_mul");
}

void apply_rope_reference(std::vector<float> &values, int heads, int head_dim,
                          int position, float theta) {
  const int half = head_dim / 2;
  for (int head = 0; head < heads; ++head) {
    const int base = head * head_dim;
    for (int pair = 0; pair < half; ++pair) {
      const float angle = position * std::pow(theta, -2.0f * pair / head_dim);
      const float first = values[base + pair];
      const float second = values[base + half + pair];
      values[base + pair] = first * std::cos(angle) - second * std::sin(angle);
      values[base + half + pair] =
          second * std::cos(angle) + first * std::sin(angle);
    }
  }
}

void test_rope(cudaStream_t stream) {
  std::vector<float> query_values = {1.0f,  2.0f, 3.0f, 4.0f,
                                     -1.0f, 1.5f, 0.5f, -2.0f};
  std::vector<float> key_values = {0.5f, -1.0f, 2.0f, 3.0f};
  const auto query = to_bf16(query_values);
  const auto key = to_bf16(key_values);
  const std::vector<int32_t> positions = {3};
  DeviceBuffer<__nv_bfloat16> device_query(query.size());
  DeviceBuffer<__nv_bfloat16> device_key(key.size());
  DeviceBuffer<int32_t> device_positions(positions.size());
  copy_to_device(device_query, query);
  copy_to_device(device_key, key);
  copy_to_device(device_positions, positions);
  RopeConfig config;
  config.theta = 10000.0f;
  kernels::rope(device_query.data(), device_key.data(), device_positions.data(),
                1, 2, 1, 4, config, DType::kBF16, ocat_stream(stream));
  check_cuda(cudaStreamSynchronize(stream), "RoPE synchronize");
  apply_rope_reference(query_values, 2, 4, 3, config.theta);
  apply_rope_reference(key_values, 1, 4, 3, config.theta);
  check_close(from_bf16(copy_from_device(device_query)), query_values, 0.03f,
              "RoPE Q");
  check_close(from_bf16(copy_from_device(device_key)), key_values, 0.03f,
              "RoPE K");
}

std::vector<float> prefill_reference(const std::vector<float> &query,
                                     const std::vector<float> &key,
                                     const std::vector<float> &value,
                                     int seq_len, int num_q_heads,
                                     int num_kv_heads, int head_dim,
                                     float scale) {
  std::vector<float> output(query.size());
  const int groups = num_q_heads / num_kv_heads;
  for (int query_position = 0; query_position < seq_len; ++query_position) {
    for (int query_head = 0; query_head < num_q_heads; ++query_head) {
      const int kv_head = query_head / groups;
      std::vector<float> scores(query_position + 1);
      for (int key_position = 0; key_position <= query_position;
           ++key_position) {
        float score = 0.0f;
        for (int column = 0; column < head_dim; ++column) {
          const int q_index =
              (query_position * num_q_heads + query_head) * head_dim + column;
          const int k_index =
              (key_position * num_kv_heads + kv_head) * head_dim + column;
          score += query[q_index] * key[k_index];
        }
        scores[key_position] = score * scale;
      }
      const float maximum = *std::max_element(scores.begin(), scores.end());
      float denominator = 0.0f;
      for (float &score : scores) {
        score = std::exp(score - maximum);
        denominator += score;
      }
      for (int column = 0; column < head_dim; ++column) {
        float result = 0.0f;
        for (int key_position = 0; key_position <= query_position;
             ++key_position) {
          const int v_index =
              (key_position * num_kv_heads + kv_head) * head_dim + column;
          result += scores[key_position] / denominator * value[v_index];
        }
        output[(query_position * num_q_heads + query_head) * head_dim +
               column] = result;
      }
    }
  }
  return output;
}

void test_attention(cudaStream_t stream) {
  constexpr int kSequence = 3;
  constexpr int kQueryHeads = 2;
  constexpr int kKvHeads = 1;
  constexpr int kHeadDim = 4;
  const std::vector<float> query_values = {
      0.2f, 0.1f,  -0.3f, 0.4f,  0.5f,  -0.2f, 0.3f,  0.1f,
      0.1f, 0.7f,  0.2f,  -0.4f, -0.3f, 0.2f,  0.8f,  0.5f,
      0.6f, -0.1f, 0.4f,  0.3f,  0.2f,  0.9f,  -0.5f, 0.1f};
  const std::vector<float> key_values = {0.2f, 0.3f, 0.1f,  -0.2f, 0.4f, -0.1f,
                                         0.5f, 0.2f, -0.3f, 0.6f,  0.2f, 0.7f};
  const std::vector<float> value_values = {1.0f, 0.0f,  0.5f,  -0.5f,
                                           0.2f, 1.2f,  -0.3f, 0.4f,
                                           0.7f, -0.8f, 0.6f,  1.0f};
  const auto query = to_bf16(query_values);
  const auto key = to_bf16(key_values);
  const auto value = to_bf16(value_values);
  DeviceBuffer<__nv_bfloat16> device_query(query.size());
  DeviceBuffer<__nv_bfloat16> device_key(key.size());
  DeviceBuffer<__nv_bfloat16> device_value(value.size());
  DeviceBuffer<__nv_bfloat16> device_output(query.size());
  copy_to_device(device_query, query);
  copy_to_device(device_key, key);
  copy_to_device(device_value, value);
  const kernels::AttnShape shape{
      kQueryHeads, kKvHeads, kHeadDim,
      1.0f / std::sqrt(static_cast<float>(kHeadDim))};
  kernels::attn_prefill_naive(device_output.data(), device_query.data(),
                              device_key.data(), device_value.data(), 1,
                              kSequence, shape, DType::kBF16,
                              ocat_stream(stream));
  check_cuda(cudaStreamSynchronize(stream), "prefill synchronize");
  const std::vector<float> quantized_query = from_bf16(query);
  const std::vector<float> quantized_key = from_bf16(key);
  const std::vector<float> quantized_value = from_bf16(value);
  const auto expected = prefill_reference(
      quantized_query, quantized_key, quantized_value, kSequence, kQueryHeads,
      kKvHeads, kHeadDim, shape.scale);
  check_close(from_bf16(copy_from_device(device_output)), expected, 0.04f,
              "prefill attention");

  DeviceBuffer<__nv_bfloat16> key_cache(key.size() * 2);
  DeviceBuffer<__nv_bfloat16> value_cache(value.size() * 2);
  check_cuda(cudaMemsetAsync(key_cache.data(), 0,
                             key_cache.size() * sizeof(__nv_bfloat16), stream),
             "cudaMemsetAsync(key cache)");
  check_cuda(
      cudaMemsetAsync(value_cache.data(), 0,
                      value_cache.size() * sizeof(__nv_bfloat16), stream),
      "cudaMemsetAsync(value cache)");
  const std::vector<int32_t> sequence_indices = {1, 1, 1};
  const std::vector<int32_t> positions = {0, 1, 2};
  DeviceBuffer<int32_t> device_sequence_indices(sequence_indices.size());
  DeviceBuffer<int32_t> device_positions(positions.size());
  copy_to_device(device_sequence_indices, sequence_indices);
  copy_to_device(device_positions, positions);
  kernels::kv_append_contiguous(
      key_cache.data(), value_cache.data(), device_key.data(),
      device_value.data(), device_sequence_indices.data(),
      device_positions.data(), kSequence, 2, kSequence, kKvHeads, kHeadDim,
      DType::kBF16, ocat_stream(stream));

  const std::vector<__nv_bfloat16> decode_row(
      query.end() - kQueryHeads * kHeadDim, query.end());
  std::vector<__nv_bfloat16> decode_query = decode_row;
  decode_query.insert(decode_query.end(), decode_row.begin(), decode_row.end());
  DeviceBuffer<__nv_bfloat16> device_decode_query(decode_query.size());
  DeviceBuffer<__nv_bfloat16> device_decode_output(decode_query.size());
  copy_to_device(device_decode_query, decode_query);
  const std::vector<int32_t> decode_slots = {1, 0};
  const std::vector<int32_t> sequence_lengths = {kSequence, kSequence};
  DeviceBuffer<int32_t> device_decode_slots(decode_slots.size());
  DeviceBuffer<int32_t> device_sequence_lengths(sequence_lengths.size());
  copy_to_device(device_decode_slots, decode_slots);
  copy_to_device(device_sequence_lengths, sequence_lengths);
  kernels::attn_decode_contiguous(
      device_decode_output.data(), device_decode_query.data(), key_cache.data(),
      value_cache.data(), device_decode_slots.data(),
      device_sequence_lengths.data(), 2, 2, kSequence, shape, DType::kBF16,
      ocat_stream(stream));
  check_cuda(cudaStreamSynchronize(stream), "decode synchronize");
  std::vector<float> expected_last(expected.end() - kQueryHeads * kHeadDim,
                                   expected.end());
  expected_last.resize(expected_last.size() * 2, 0.0f);
  check_close(from_bf16(copy_from_device(device_decode_output)), expected_last,
              0.04f, "decode attention");
}

void test_sampling(cudaStream_t stream) {
  const std::vector<float> logits = {0.0f,  2.0f,  2.0f, -1.0f, 1.0f,
                                     -3.0f, -1.0f, 0.0f, 4.0f,  3.0f};
  DeviceBuffer<float> device_logits(logits.size());
  DeviceBuffer<TokenId> device_tokens(2);
  copy_to_device(device_logits, logits);
  kernels::greedy_sample(device_tokens.data(), device_logits.data(), 2, 5,
                         ocat_stream(stream));
  check_cuda(cudaStreamSynchronize(stream), "sampling synchronize");
  check(copy_from_device(device_tokens) == std::vector<TokenId>({1, 3}),
        "greedy sampling mismatch");
}

void test_memory_pool() {
  MemoryPoolConfig config;
  config.weight_bytes = 4096;
  config.activation_bytes = 2048;
  config.workspace_bytes = 1024;
  config.pinned_host_bytes = 512;
  MemoryPool pool(config);
  void *first = pool.allocate(Arena::kWeights, 17);
  void *second = pool.allocate(Arena::kWeights, 31);
  check(reinterpret_cast<uintptr_t>(first) % 256 == 0,
        "weight allocation is not aligned");
  check(reinterpret_cast<uintptr_t>(second) % 256 == 0,
        "second weight allocation is not aligned");
  pool.allocate(Arena::kActivations, 512);
  check(pool.used(Arena::kActivations) == 512, "activation usage mismatch");
  pool.reset(Arena::kActivations);
  check(pool.used(Arena::kActivations) == 0, "activation reset failed");
  check(pool.allocate_pinned(128) != nullptr, "pinned allocation failed");
}

void test_cublaslt(cudaStream_t stream) {
  const std::vector<float> activation_values = {1.0f,  2.0f, 3.0f,
                                                -1.0f, 0.5f, 2.0f};
  const std::vector<float> weight_values = {1.0f, 0.0f, 2.0f,  -1.0f,
                                            3.0f, 0.5f, 0.25f, -0.5f,
                                            1.0f, 2.0f, 1.0f,  -1.0f};
  const auto activation = to_bf16(activation_values);
  const auto weight = to_bf16(weight_values);
  const auto bias = to_bf16(std::vector<float>{0.5f, -1.0f, 2.0f, -0.25f});
  DeviceBuffer<__nv_bfloat16> device_activation(activation.size());
  DeviceBuffer<__nv_bfloat16> device_weight(weight.size());
  DeviceBuffer<__nv_bfloat16> device_bias(bias.size());
  DeviceBuffer<__nv_bfloat16> device_output(8);
  copy_to_device(device_activation, activation);
  copy_to_device(device_weight, weight);
  copy_to_device(device_bias, bias);

  GemmProblem problem;
  problem.m = 2;
  problem.n = 4;
  problem.k = 3;
  problem.epilogue = GemmEpilogue::kBias;
  auto prepared = [&] {
    CublasLtBackend backend;
    return backend.prepare(problem, 8 * 1024 * 1024, device_bias.data());
  }();
  DeviceBuffer<std::byte> workspace(
      std::max<size_t>(prepared.workspace_bytes(), 1));
  prepared.run(device_activation.data(), device_weight.data(),
               device_output.data(), workspace.data(), workspace.size(),
               ocat_stream(stream));
  check_cuda(cudaStreamSynchronize(stream), "cuBLASLt synchronize");

  std::vector<float> expected(8);
  const auto quantized_activation = from_bf16(activation);
  const auto quantized_weight = from_bf16(weight);
  const auto quantized_bias = from_bf16(bias);
  for (int row = 0; row < 2; ++row) {
    for (int output = 0; output < 4; ++output) {
      float sum = 0.0f;
      for (int column = 0; column < 3; ++column) {
        sum += quantized_activation[row * 3 + column] *
               quantized_weight[output * 3 + column];
      }
      expected[row * 4 + output] =
          sum + quantized_bias[static_cast<size_t>(output)];
    }
  }
  check_close(from_bf16(copy_from_device(device_output)), expected, 0.05f,
              "cuBLASLt GEMM");
}

void test_cuda_graph(cudaStream_t stream) {
  DeviceBuffer<int> output(1);
  const std::vector<int> initial = {7};
  copy_to_device(output, initial);
  CudaGraphConfig config;
  config.decode_buckets = {1, 2};
  CudaGraphManager graphs(config);
  check(graphs.select_bucket(2) == 2, "CUDA graph bucket mismatch");
  graphs.capture(1, [&](Stream capture_stream) {
    check_cuda(cudaMemsetAsync(output.data(), 0, sizeof(int),
                               reinterpret_cast<cudaStream_t>(capture_stream)),
               "cudaMemsetAsync(graph)");
  });
  check(graphs.has_graph(1), "captured CUDA graph is missing");
  graphs.replay(1, ocat_stream(stream));
  check_cuda(cudaStreamSynchronize(stream), "CUDA graph synchronize");
  check(copy_from_device(output) == std::vector<int>({0}),
        "CUDA graph replay did not run");
}

}  // namespace

int main() {
  int device_count = 0;
  const cudaError_t device_status = cudaGetDeviceCount(&device_count);
  if (device_status == cudaErrorNoDevice ||
      device_status == cudaErrorInsufficientDriver || device_count == 0) {
    cudaGetLastError();
    return 77;
  }
  check_cuda(device_status, "cudaGetDeviceCount");
  check_cuda(cudaSetDevice(0), "cudaSetDevice");
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "cudaStreamCreateWithFlags");
  try {
    test_basic_kernels(stream);
    test_norm_and_activation(stream);
    test_rope(stream);
    test_attention(stream);
    test_sampling(stream);
    test_memory_pool();
    test_cublaslt(stream);
    test_cuda_graph(stream);
  } catch (...) {
    cudaStreamDestroy(stream);
    throw;
  }
  check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
  return 0;
}
