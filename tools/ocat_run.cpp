#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "ocat/engine.h"

namespace {

std::vector<ocat::TokenId> parse_tokens(std::string_view text) {
  std::vector<ocat::TokenId> tokens;
  size_t begin = 0;
  while (begin < text.size()) {
    const size_t end = text.find(',', begin);
    const std::string_view item =
        text.substr(begin, end == std::string_view::npos ? text.size() - begin
                                                         : end - begin);
    ocat::TokenId token = 0;
    const auto result =
        std::from_chars(item.data(), item.data() + item.size(), token);
    if (item.empty() || result.ec != std::errc{} ||
        result.ptr != item.data() + item.size()) {
      throw std::invalid_argument(
          "prompt must contain comma-separated token ids");
    }
    tokens.push_back(token);
    if (end == std::string_view::npos) break;
    begin = end + 1;
  }
  if (tokens.empty()) {
    throw std::invalid_argument("prompt must contain at least one token id");
  }
  return tokens;
}

int parse_positive_int(std::string_view text) {
  int value = 0;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
      value <= 0) {
    throw std::invalid_argument("max_new_tokens must be a positive integer");
  }
  return value;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 3 || argc > 4) {
    std::cerr << "usage: ocat-run ARTIFACT TOKEN_IDS [MAX_NEW_TOKENS]\n";
    return 2;
  }
  try {
    ocat::EngineConfig config;
    config.model_path = argv[1];
    ocat::SamplingParams sampling;
    if (argc == 4) {
      sampling.max_new_tokens = parse_positive_int(argv[3]);
    }
    ocat::Engine engine(config);
    const auto output = engine.generate(parse_tokens(argv[2]), sampling);
    for (size_t index = 0; index < output.size(); ++index) {
      if (index != 0) std::cout << ',';
      std::cout << output[index];
    }
    std::cout << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "ocat-run: " << error.what() << '\n';
    return 1;
  }
}
