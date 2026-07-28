#include <cuda_runtime_api.h>

#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ocat/engine.h"

int main(int argc, char **argv) {
  if (argc != 2) {
    throw std::invalid_argument("expected an artifact directory");
  }
  int device_count = 0;
  const cudaError_t status = cudaGetDeviceCount(&device_count);
  if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
      device_count == 0) {
    cudaGetLastError();
    return 77;
  }
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
  ocat::EngineConfig config;
  config.model_path = argv[1];
  config.max_seq_len = 8;
  ocat::Engine engine(config);
  const std::vector<float> logits = engine.prefill_logits({1, 2});
  std::cout << std::setprecision(9) << "LOGITS";
  for (const float value : logits) std::cout << ' ' << value;
  std::cout << '\n';
  const auto forced = engine.teacher_forced_logits({1, 2}, {3});
  std::cout << "FORCED";
  for (const float value : forced.back()) std::cout << ' ' << value;
  std::cout << '\n';
  ocat::SamplingParams sampling;
  sampling.max_new_tokens = 2;
  const std::vector<ocat::TokenId> output = engine.generate({1, 2}, sampling);
  std::cout << "TOKENS";
  for (const ocat::TokenId token : output) std::cout << ' ' << token;
  std::cout << '\n';
}
